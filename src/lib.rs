mod mask;

use image::{GrayImage, ImageBuffer, Rgb, RgbImage};
use libblur::{
  BlurImage, BlurImageMut, ConvolutionMode, EdgeMode, EdgeMode2D, FastBlurChannels,
  GaussianBlurParams, ThreadingPolicy, gaussian_blur,
};
use mask::{Blob, Mask};
use napi::Result;
use napi::bindgen_prelude::*;
use napi_derive::napi;
use std::path::Path;

#[napi]
pub struct ImageProcessor {
  pub width: u32,
  pub height: u32,
  blur_buf_a: Vec<u8>,
  blur_buf_b: Vec<u8>,
  buf_phase: bool,
  has_previous: bool,
  diff_buffer: Vec<u8>,
  mask: Mask,
}

#[napi]
pub type BoundingBox = [u32; 4]; // [x, y, x + w, y + h]

const MAX_RAW_BLOBS: usize = 1000;
const MAX_COVERAGE: f64 = 0.8;

fn boxes_touch_padded(a: &Blob, b: &Blob, pad: u32) -> bool {
  a.min_x <= b.max_x.saturating_add(pad)
    && b.min_x <= a.max_x.saturating_add(pad)
    && a.min_y <= b.max_y.saturating_add(pad)
    && b.min_y <= a.max_y.saturating_add(pad)
}

fn merge_into(target: &mut Blob, other: &Blob) {
  target.min_x = target.min_x.min(other.min_x);
  target.min_y = target.min_y.min(other.min_y);
  target.max_x = target.max_x.max(other.max_x);
  target.max_y = target.max_y.max(other.max_y);
  target.area += other.area;
}

fn cluster_blobs(blobs: Vec<Blob>, pad: u32, min_area: u32) -> Vec<Blob> {
  let mut clusters: Vec<Blob> = Vec::new();

  for blob in blobs {
    match clusters
      .iter_mut()
      .find(|cluster| boxes_touch_padded(cluster, &blob, pad))
    {
      Some(cluster) => merge_into(cluster, &blob),
      None => clusters.push(blob),
    }
  }

  // merging can bring previously separate clusters into range of each other
  loop {
    let mut merged_any = false;
    let mut i = 0;
    while i < clusters.len() {
      let mut j = i + 1;
      while j < clusters.len() {
        if boxes_touch_padded(&clusters[i], &clusters[j], pad) {
          let other = clusters.swap_remove(j);
          merge_into(&mut clusters[i], &other);
          merged_any = true;
        } else {
          j += 1;
        }
      }
      i += 1;
    }
    if !merged_any {
      break;
    }
  }

  clusters.retain(|cluster| cluster.area >= min_area);
  clusters.sort_by_key(|c| std::cmp::Reverse(c.area));
  clusters
}

#[napi]
impl ImageProcessor {
  #[napi(constructor)]
  pub fn new(width: u32, height: u32) -> Self {
    let num_pixels = (width * height) as usize;
    ImageProcessor {
      width,
      height,
      blur_buf_a: vec![0u8; num_pixels],
      blur_buf_b: vec![0u8; num_pixels],
      buf_phase: false,
      has_previous: false,
      diff_buffer: vec![0u8; num_pixels],
      mask: Mask::new(width as usize, height as usize),
    }
  }

  #[napi]
  pub fn process_image(
    &mut self,
    frame: Uint8Array,
    threshold: u8,
    kernel_size: u8,
    dilate_size: u8,
    min_area: u32,
    update_reference: Option<bool>,
  ) -> Result<Vec<BoundingBox>> {
    let w = self.width as usize;
    let h = self.height as usize;

    {
      let current_buf = if self.buf_phase {
        &mut self.blur_buf_a
      } else {
        &mut self.blur_buf_b
      };
      Self::gaussian_blur_static(
        frame.as_ref(),
        current_buf.as_mut_slice(),
        w,
        h,
        kernel_size,
      )?;
    }

    if !self.has_previous {
      self.has_previous = true;
      self.buf_phase = !self.buf_phase;
      return Ok(vec![]);
    }

    let (previous_slice, current_slice) = if self.buf_phase {
      (self.blur_buf_b.as_slice(), self.blur_buf_a.as_slice())
    } else {
      (self.blur_buf_a.as_slice(), self.blur_buf_b.as_slice())
    };
    Self::detect_frame_differences(
      current_slice,
      previous_slice,
      &mut self.diff_buffer,
      threshold,
    );

    // a still picture has nothing to grow or label
    let blobs = if self.mask.load(&self.diff_buffer) {
      self.mask.dilate(dilate_size as usize);
      self.mask.blobs()
    } else {
      Vec::new()
    };

    if blobs.len() > MAX_RAW_BLOBS {
      self.buf_phase = !self.buf_phase;
      return Ok(vec![[0, 0, self.width, self.height]]);
    }

    let pad = (w.min(h) / 6) as u32;
    let clusters = cluster_blobs(blobs, pad, min_area);

    // clusters are pairwise disjoint after merging, the plain sum is exact
    let coverage: u64 = clusters
      .iter()
      .map(|c| ((c.max_x - c.min_x) as u64) * ((c.max_y - c.min_y) as u64))
      .sum();
    if coverage as f64 > MAX_COVERAGE * (w as f64) * (h as f64) {
      self.buf_phase = !self.buf_phase;
      return Ok(vec![[0, 0, self.width, self.height]]);
    }

    if update_reference.unwrap_or(true) {
      self.buf_phase = !self.buf_phase;
    }

    Ok(
      clusters
        .iter()
        .map(|c| [c.min_x, c.min_y, c.max_x, c.max_y])
        .collect(),
    )
  }

  #[napi]
  pub fn reconfigure(&mut self, width: u32, height: u32) {
    if self.width != width || self.height != height {
      self.width = width;
      self.height = height;
      self.has_previous = false;
      self.buf_phase = false;
      let num_pixels = (width * height) as usize;
      self.blur_buf_a.resize(num_pixels, 0);
      self.blur_buf_b.resize(num_pixels, 0);
      self.diff_buffer.resize(num_pixels, 0);
      self.mask = Mask::new(width as usize, height as usize);
    }
  }

  #[napi]
  pub fn reset_state(&mut self) {
    self.has_previous = false;
    self.buf_phase = false;
  }

  #[napi]
  #[allow(clippy::too_many_arguments)]
  pub fn process_image_debug(
    &mut self,
    frame: Uint8Array,
    threshold: u8,
    kernel_size: u8,
    dilate_size: u8,
    min_area: u32,
    output_dir: String,
    prefix: String,
  ) -> Result<Vec<BoundingBox>> {
    let w = self.width as usize;
    let h = self.height as usize;

    {
      let current_buf = if self.buf_phase {
        &mut self.blur_buf_a
      } else {
        &mut self.blur_buf_b
      };
      Self::gaussian_blur_static(
        frame.as_ref(),
        current_buf.as_mut_slice(),
        w,
        h,
        kernel_size,
      )?;
    }

    {
      let current_buf = if self.buf_phase {
        self.blur_buf_a.as_slice()
      } else {
        self.blur_buf_b.as_slice()
      };
      self.save_debug_image(
        current_buf,
        &output_dir,
        &format!("{}_1_blurred.png", prefix),
      )?;
    }

    if !self.has_previous {
      self.has_previous = true;
      self.buf_phase = !self.buf_phase;
      return Ok(vec![]);
    }

    {
      let (previous_slice, current_slice) = if self.buf_phase {
        (self.blur_buf_b.as_slice(), self.blur_buf_a.as_slice())
      } else {
        (self.blur_buf_a.as_slice(), self.blur_buf_b.as_slice())
      };
      Self::detect_frame_differences(
        current_slice,
        previous_slice,
        &mut self.diff_buffer,
        threshold,
      );
    }

    self.save_debug_image(
      &self.diff_buffer,
      &output_dir,
      &format!("{}_2_difference.png", prefix),
    )?;

    self.mask.load(&self.diff_buffer);
    self.mask.dilate(dilate_size as usize);
    let dilated = self.mask.to_bytes();

    self.save_debug_image(&dilated, &output_dir, &format!("{}_3_dilated.png", prefix))?;

    let blobs = self.mask.blobs();

    let bounding_boxes: Vec<BoundingBox> = if blobs.len() > MAX_RAW_BLOBS {
      vec![[0, 0, self.width, self.height]]
    } else {
      let pad = (w.min(h) / 6) as u32;
      cluster_blobs(blobs, pad, min_area)
        .iter()
        .map(|c| [c.min_x, c.min_y, c.max_x, c.max_y])
        .collect()
    };

    self.save_debug_image_with_boxes(
      &dilated,
      &bounding_boxes,
      &output_dir,
      &format!("{}_4_bounding_boxes.png", prefix),
    )?;

    self.buf_phase = !self.buf_phase;

    Ok(bounding_boxes)
  }

  fn gaussian_blur_static(
    input: &[u8],
    output: &mut [u8],
    width: usize,
    height: usize,
    kernel_size: u8,
  ) -> Result<()> {
    let src_image = BlurImage::borrow(input, width as u32, height as u32, FastBlurChannels::Plane);

    let mut dst_image =
      BlurImageMut::borrow(output, width as u32, height as u32, FastBlurChannels::Plane);

    let params = GaussianBlurParams {
      x_kernel: kernel_size as u32,
      x_sigma: 0.0,
      y_kernel: kernel_size as u32,
      y_sigma: 0.0,
    };

    gaussian_blur(
      &src_image,
      &mut dst_image,
      params,
      EdgeMode2D::new(EdgeMode::Clamp),
      ThreadingPolicy::Single,
      ConvolutionMode::FixedPoint,
    )
    .map_err(|e| napi::Error::from_reason(format!("Gaussian blur failed: {}", e)))
  }

  fn detect_frame_differences(
    current_frame: &[u8],
    previous_frame: &[u8],
    output: &mut [u8],
    threshold: u8,
  ) {
    // max - min with a wrapped bool vectorizes well, abs_diff with if/else ran 3x slower on NEON
    for ((out, &current), &previous) in output.iter_mut().zip(current_frame).zip(previous_frame) {
      let diff = current.max(previous) - current.min(previous);
      *out = 0u8.wrapping_sub((diff >= threshold) as u8);
    }
  }

  fn save_debug_image(&self, data: &[u8], output_dir: &str, filename: &str) -> Result<()> {
    let img = GrayImage::from_raw(self.width, self.height, data.to_vec())
      .ok_or_else(|| napi::Error::from_reason("Failed to create image"))?;

    let path = Path::new(output_dir).join(filename);
    img
      .save(&path)
      .map_err(|e| napi::Error::from_reason(format!("Failed to save image: {}", e)))?;

    Ok(())
  }

  fn save_debug_image_with_boxes(
    &self,
    data: &[u8],
    boxes: &[BoundingBox],
    output_dir: &str,
    filename: &str,
  ) -> Result<()> {
    let mut rgb_img: RgbImage = ImageBuffer::new(self.width, self.height);

    for (i, pixel) in data.iter().enumerate() {
      let x = (i % self.width as usize) as u32;
      let y = (i / self.width as usize) as u32;
      rgb_img.put_pixel(x, y, Rgb([*pixel, *pixel, *pixel]));
    }

    for bbox in boxes {
      let (x1, y1, x2, y2) = (bbox[0], bbox[1], bbox[2], bbox[3]);

      for x in x1..x2 {
        if y1 < self.height {
          rgb_img.put_pixel(x, y1, Rgb([255, 0, 0]));
        }
        if y2 - 1 < self.height {
          rgb_img.put_pixel(x, y2 - 1, Rgb([255, 0, 0]));
        }
      }

      for y in y1..y2 {
        if x1 < self.width {
          rgb_img.put_pixel(x1, y, Rgb([255, 0, 0]));
        }
        if x2 - 1 < self.width {
          rgb_img.put_pixel(x2 - 1, y, Rgb([255, 0, 0]));
        }
      }
    }

    let path = Path::new(output_dir).join(filename);
    rgb_img
      .save(&path)
      .map_err(|e| napi::Error::from_reason(format!("Failed to save image: {}", e)))?;

    Ok(())
  }
}
