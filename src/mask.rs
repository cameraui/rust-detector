use crate::MAX_RAW_BLOBS;

pub struct Blob {
  pub min_x: u32,
  pub min_y: u32,
  pub max_x: u32, // exclusive
  pub max_y: u32, // exclusive
  pub area: u32,
}

#[derive(Clone, Copy)]
struct Run {
  start: u32,
  end: u32, // exclusive
  y: u32,
  parent: u32,
}

/// Binary image with one bit per pixel. Working on 64 pixels at once beats byte-wise SIMD here and
/// needs no CPU-specific code.
#[derive(Default)]
pub struct Mask {
  width: usize,
  height: usize,
  words_per_row: usize,
  bits: Vec<u64>,
  scratch: Vec<u64>,
  runs: Vec<Run>,
  blob_of_root: Vec<u32>,
}

impl Mask {
  pub fn new(width: usize, height: usize) -> Self {
    let words_per_row = width.div_ceil(64);
    Mask {
      width,
      height,
      words_per_row,
      bits: vec![0; words_per_row * height],
      scratch: vec![0; words_per_row * height],
      ..Default::default()
    }
  }

  /// Takes over a byte image of 0 and 255, returns whether any pixel is set.
  pub fn load(&mut self, bytes: &[u8]) -> bool {
    if self.bits.is_empty() {
      return false;
    }

    let mut any = 0u64;
    let rows = bytes.chunks_exact(self.width);
    for (row, words) in rows.zip(self.bits.chunks_exact_mut(self.words_per_row)) {
      for (pixels, word) in row.chunks(64).zip(words) {
        *word = pack(pixels);
        any |= *word;
      }
    }
    any != 0
  }

  /// Grows every set pixel to a square of `2 * radius + 1`, cut off at the borders.
  pub fn dilate(&mut self, radius: usize) {
    if radius == 0 || self.bits.is_empty() {
      return;
    }

    let n = self.words_per_row;
    let last_word = match self.width % 64 {
      0 => u64::MAX,
      used => (1 << used) - 1,
    };

    self.scratch.fill(0);
    for y in 0..self.height {
      let row = &mut self.bits[y * n..(y + 1) * n];
      if row.iter().all(|&word| word == 0) {
        continue;
      }

      // every step doubles the covered distance
      let mut covered = 1;
      while covered <= radius {
        let step = covered.min(radius + 1 - covered);
        spread_left(row, step);
        spread_right(row, step);
        covered += step;
      }
      row[n - 1] &= last_word;

      let to = (y + radius + 1).min(self.height);
      for target in self.scratch[y.saturating_sub(radius) * n..to * n].chunks_exact_mut(n) {
        for (word, &grown) in target.iter_mut().zip(row.iter()) {
          *word |= grown;
        }
      }
    }
    std::mem::swap(&mut self.bits, &mut self.scratch);
  }

  /// 4-connected regions, ordered by their first pixel. Stops one past `MAX_RAW_BLOBS`.
  pub fn blobs(&mut self) -> Vec<Blob> {
    self.link_runs();

    let mut blobs: Vec<Blob> = Vec::new();
    self.blob_of_root.clear();
    self.blob_of_root.resize(self.runs.len(), 0);

    for i in 0..self.runs.len() {
      let root = find_root(&mut self.runs, i);
      let run = self.runs[i];

      if root == i {
        if blobs.len() > MAX_RAW_BLOBS {
          break;
        }
        self.blob_of_root[i] = blobs.len() as u32;
        blobs.push(Blob {
          min_x: run.start,
          min_y: run.y,
          max_x: run.end,
          max_y: run.y + 1,
          area: run.end - run.start,
        });
      } else {
        // a root always precedes its members
        let blob = &mut blobs[self.blob_of_root[root] as usize];
        blob.min_x = blob.min_x.min(run.start);
        blob.max_x = blob.max_x.max(run.end);
        blob.max_y = run.y + 1;
        blob.area += run.end - run.start;
      }
    }
    blobs
  }

  pub fn to_bytes(&self) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(self.width * self.height);
    for y in 0..self.height {
      let row = &self.bits[y * self.words_per_row..];
      bytes.extend((0..self.width).map(|x| {
        if row[x / 64] >> (x % 64) & 1 == 1 {
          255
        } else {
          0
        }
      }));
    }
    bytes
  }

  fn link_runs(&mut self) {
    self.runs.clear();

    let mut above = 0..0;
    for y in 0..self.height {
      let first = self.runs.len();
      let row = &self.bits[y * self.words_per_row..(y + 1) * self.words_per_row];
      collect_runs(row, y as u32, &mut self.runs);

      let mut candidate = above.start;
      for i in first..self.runs.len() {
        let Run { start, end, .. } = self.runs[i];
        while candidate < above.end && self.runs[candidate].end <= start {
          candidate += 1;
        }
        let mut j = candidate;
        while j < above.end && self.runs[j].start < end {
          // the smaller index stays root, that keeps the order of the first pixels
          let a = find_root(&mut self.runs, i);
          let b = find_root(&mut self.runs, j);
          self.runs[a.max(b)].parent = a.min(b) as u32;
          j += 1;
        }
      }
      above = first..self.runs.len();
    }
  }
}

fn pack(pixels: &[u8]) -> u64 {
  let mut word = 0;
  let mut shift = 0;
  let (chunks, remainder) = pixels.as_chunks::<8>();
  for chunk in chunks {
    let lowest = u64::from_le_bytes(*chunk) & 0x0101_0101_0101_0101;
    // the multiplication gathers the lowest bit of all 8 bytes in the top byte
    word |= (lowest.wrapping_mul(0x0102_0408_1020_4080) >> 56) << shift;
    shift += 8;
  }
  for &pixel in remainder {
    word |= ((pixel & 1) as u64) << shift;
    shift += 1;
  }
  word
}

fn spread_left(row: &mut [u64], distance: usize) {
  let (words, bits) = (distance / 64, distance % 64);
  for i in 0..row.len().saturating_sub(words) {
    let mut moved = row[i + words] >> bits;
    if bits != 0 && i + words + 1 < row.len() {
      moved |= row[i + words + 1] << (64 - bits);
    }
    row[i] |= moved;
  }
}

fn spread_right(row: &mut [u64], distance: usize) {
  let (words, bits) = (distance / 64, distance % 64);
  for i in (words..row.len()).rev() {
    let mut moved = row[i - words] << bits;
    if bits != 0 && i > words {
      moved |= row[i - words - 1] >> (64 - bits);
    }
    row[i] |= moved;
  }
}

fn collect_runs(row: &[u64], y: u32, runs: &mut Vec<Run>) {
  let first = runs.len();
  for (i, &bits) in row.iter().enumerate() {
    let base = (i * 64) as u32;
    let mut rest = bits;
    while rest != 0 {
      let offset = rest.trailing_zeros();
      let length = (rest >> offset).trailing_ones();
      let (start, end) = (base + offset, base + offset + length);
      rest = if offset + length == 64 {
        0
      } else {
        rest & (u64::MAX << (offset + length))
      };

      let parent = runs.len() as u32;
      match runs[first..].last_mut() {
        // continues across the word border
        Some(previous) if previous.end == start => previous.end = end,
        _ => runs.push(Run {
          start,
          end,
          y,
          parent,
        }),
      }
    }
  }
}

fn find_root(runs: &mut [Run], mut i: usize) -> usize {
  while runs[i].parent as usize != i {
    let grandparent = runs[runs[i].parent as usize].parent;
    runs[i].parent = grandparent;
    i = grandparent as usize;
  }
  i
}

#[cfg(test)]
mod tests {
  use super::*;

  type Region = (u32, u32, u32, u32, u32);

  fn naive_dilate(image: &[u8], w: usize, h: usize, r: usize) -> Vec<u8> {
    let mut rows = vec![0; w * h];
    let mut out = vec![0; w * h];
    for y in 0..h {
      for x in 0..w {
        let window = y * w + x.saturating_sub(r)..y * w + (x + r + 1).min(w);
        rows[y * w + x] = *image[window].iter().max().unwrap();
      }
    }
    for y in 0..h {
      for x in 0..w {
        out[y * w + x] = (y.saturating_sub(r)..(y + r + 1).min(h))
          .map(|yy| rows[yy * w + x])
          .max()
          .unwrap();
      }
    }
    out
  }

  fn naive_blobs(image: &[u8], w: usize, h: usize) -> Vec<Region> {
    let mut seen = vec![false; w * h];
    let mut regions = Vec::new();
    for first in 0..w * h {
      if image[first] == 0 || seen[first] {
        continue;
      }
      let (mut x1, mut y1, mut x2, mut y2, mut area) = (u32::MAX, u32::MAX, 0, 0, 0);
      let mut stack = vec![first];
      seen[first] = true;
      while let Some(i) = stack.pop() {
        let (x, y) = (i % w, i / w);
        x1 = x1.min(x as u32);
        y1 = y1.min(y as u32);
        x2 = x2.max(x as u32 + 1);
        y2 = y2.max(y as u32 + 1);
        area += 1;
        let neighbours = [
          (x > 0).then(|| i - 1),
          (x + 1 < w).then_some(i + 1),
          (y > 0).then(|| i - w),
          (y + 1 < h).then_some(i + w),
        ];
        for n in neighbours.into_iter().flatten() {
          if image[n] != 0 && !seen[n] {
            seen[n] = true;
            stack.push(n);
          }
        }
      }
      regions.push((x1, y1, x2, y2, area));
    }
    regions
  }

  #[test]
  fn matches_a_naive_implementation() {
    let mut state = 7u64;
    let mut random = || {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      state
    };

    let mut over_limit = 0;
    for w in [1, 2, 31, 63, 64, 65, 127, 128, 200, 320] {
      for h in [1, 2, 7, 48, 90] {
        for density in [0, 1, 20, 120, 400, 900] {
          for radius in [0, 1, 2, 5, 8, 31, 70] {
            let image: Vec<u8> = (0..w * h)
              .map(|_| if random() % 1000 < density { 255 } else { 0 })
              .collect();
            let case = format!("{w}x{h}, density {density}, radius {radius}");

            let mut mask = Mask::new(w, h);
            assert_eq!(mask.load(&image), image.contains(&255), "{case}");
            assert_eq!(mask.to_bytes(), image, "{case}");

            mask.dilate(radius);
            let dilated = naive_dilate(&image, w, h, radius);
            assert_eq!(mask.to_bytes(), dilated, "{case}");

            let blobs = mask.blobs();
            let expected = naive_blobs(&dilated, w, h);
            if expected.len() > MAX_RAW_BLOBS {
              assert_eq!(blobs.len(), MAX_RAW_BLOBS + 1, "{case}");
              over_limit += 1;
              continue;
            }
            let regions: Vec<Region> = blobs
              .iter()
              .map(|b| (b.min_x, b.min_y, b.max_x, b.max_y, b.area))
              .collect();
            assert_eq!(regions, expected, "{case}");
          }
        }
      }
    }
    assert!(over_limit > 0);
  }
}
