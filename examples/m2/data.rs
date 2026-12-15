use std::{collections::BTreeMap, fs, io, path::Path};

pub fn invalid(message: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.to_string())
}

pub struct Rng(pub u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    pub fn index(&mut self, n: usize) -> usize {
        let bound = n as u64;
        let cutoff = bound.wrapping_neg() % bound;
        loop {
            let value = self.next();
            if value >= cutoff {
                return (value % bound) as usize;
            }
        }
    }

    pub fn normal(&mut self) -> f32 {
        let unit = |bits: u64| ((bits >> 11) as f64 + 0.5) / ((1u64 << 53) as f64);
        let u = unit(self.next());
        let v = unit(self.next());
        ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
    }

    pub fn shuffle(&mut self, rows: &mut [impl Sized]) {
        for i in (1..rows.len()).rev() {
            rows.swap(i, self.index(i + 1));
        }
    }
}

pub fn checksum(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf29ce484222325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    })
}

pub struct Dataset {
    pub name: &'static str,
    pub source: &'static str,
    pub checksum: u64,
    pub d: usize,
    pub o: usize,
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub image: Option<(usize, usize, Vec<u8>)>,
}

impl Dataset {
    pub fn len(&self) -> usize {
        self.y.len() / self.o
    }

    pub fn generated(name: &'static str) -> Self {
        let (d, x, y) = if name == "sine" {
            let x = (0..4096)
                .map(|i| (2. * f64::from(i) / 4095. - 1.) * std::f64::consts::PI)
                .map(|v| v as f32)
                .collect::<Vec<_>>();
            let y = x.iter().map(|v| v.sin()).collect();
            (1, x, y)
        } else {
            let mut x = Vec::new();
            let mut y = Vec::new();
            for i in 0..128 {
                for j in 0..128 {
                    let a = 2. * f64::from(j) / 127. - 1.;
                    let b = 2. * f64::from(i) / 127. - 1.;
                    x.extend([a as f32, b as f32]);
                    y.push(
                        ((-8. * ((a - 0.3).powi(2) + b * b)).exp()
                            - 0.5 * (-16. * ((a + 0.4).powi(2) + (b - 0.2).powi(2))).exp())
                            as f32,
                    );
                }
            }
            (2, x, y)
        };
        let checksum = checksum(x.iter().chain(&y).flat_map(|x| x.to_le_bytes()));
        Self {
            name,
            source: "vktensor-generated-v1",
            checksum,
            d,
            o: 1,
            x,
            y,
            image: None,
        }
    }

    pub fn tabular(name: &'static str, path: &Path) -> io::Result<Self> {
        let (d, rows, sep, header, source) = match name {
            "concrete" => (
                8,
                1030,
                ',',
                "cement",
                "UCI Concrete Compressive Strength (165)",
            ),
            "wine-red" => (
                11,
                1599,
                ';',
                "fixed acidity",
                "UCI Wine Quality (186), red",
            ),
            "wine-white" => (
                11,
                4898,
                ';',
                "fixed acidity",
                "UCI Wine Quality (186), white",
            ),
            _ => return Err(invalid(format!("unknown tabular dataset {name}"))),
        };
        let bytes = fs::read(path)?;
        let text = std::str::from_utf8(&bytes).map_err(invalid)?;
        let mut x = Vec::with_capacity(rows * d);
        let mut y = Vec::with_capacity(rows);
        for (i, line) in text.trim_start_matches('\u{feff}').lines().enumerate() {
            let fields = line.split(sep).map(|s| s.trim().trim_matches('"'));
            if i == 0
                && fields
                    .clone()
                    .next()
                    .is_some_and(|s| s.to_ascii_lowercase().starts_with(header))
            {
                if fields.count() != d + 1 {
                    return Err(invalid(format!(
                        "{}: incorrect header width",
                        path.display()
                    )));
                }
                continue;
            }
            let parsed = fields
                .map(|s| s.parse::<f32>())
                .collect::<Result<Vec<_>, _>>();
            match parsed {
                Ok(v) if v.len() == d + 1 && v.iter().all(|v| v.is_finite()) => {
                    x.extend_from_slice(&v[..d]);
                    y.push(v[d]);
                }
                _ => {
                    return Err(invalid(format!(
                        "{}:{}: expected {} finite columns",
                        path.display(),
                        i + 1,
                        d + 1
                    )));
                }
            }
        }
        if y.len() != rows {
            return Err(invalid(format!(
                "{}: expected {rows} rows, found {}",
                path.display(),
                y.len()
            )));
        }
        Ok(Self {
            name,
            source,
            checksum: checksum(bytes),
            d,
            o: 1,
            x,
            y,
            image: None,
        })
    }

    pub fn photograph(path: &Path) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        let mut at = 0;
        let mut token = || -> io::Result<&[u8]> {
            while at < bytes.len() {
                if bytes[at].is_ascii_whitespace() {
                    at += 1;
                } else if bytes[at] == b'#' {
                    at += bytes[at..]
                        .iter()
                        .position(|&b| b == b'\n')
                        .unwrap_or(bytes.len() - at);
                } else {
                    break;
                }
            }
            let start = at;
            at += bytes[at..]
                .iter()
                .position(|b| b.is_ascii_whitespace())
                .unwrap_or(bytes.len() - at);
            if at == start {
                Err(invalid("truncated PPM header"))
            } else {
                Ok(&bytes[start..at])
            }
        };
        if token()? != b"P6" {
            return Err(invalid("use a binary P6 RGB PPM photograph"));
        }
        let size = |token: &[u8]| -> io::Result<usize> {
            std::str::from_utf8(token)
                .map_err(invalid)?
                .parse()
                .map_err(invalid)
        };
        let (width, height) = (size(token()?)?, size(token()?)?);
        if token()? != b"255" || width < 2 || height < 2 {
            return Err(invalid(
                "PPM must have max value 255 and both dimensions >= 2",
            ));
        }
        let payload = if bytes[at..].starts_with(b"\r\n") {
            at + 2
        } else {
            at + 1
        };
        let pixels = width
            .checked_mul(height)
            .ok_or_else(|| invalid("PPM size overflows"))?;
        let rgb = bytes
            .get(payload..)
            .filter(|rgb| Some(rgb.len()) == pixels.checked_mul(3))
            .ok_or_else(|| invalid("PPM payload length does not match dimensions"))?;
        let mut x = Vec::with_capacity(2 * pixels);
        let coord = |v, n| (2. * v as f64 / (n - 1) as f64 - 1.) as f32;
        for i in 0..height {
            for j in 0..width {
                x.extend([coord(j, width), coord(i, height)]);
            }
        }
        let y = rgb.iter().map(|&v| f32::from(v) / 255.).collect();
        Ok(Self {
            name: "photo",
            source: "locally supplied photograph",
            checksum: checksum(bytes.iter().copied()),
            d: 2,
            o: 3,
            x,
            y,
            image: Some((width, height, rgb.to_vec())),
        })
    }
}

#[derive(Clone, Copy)]
pub struct Scale {
    pub mean: f64,
    pub sd: f64,
    pub constant: bool,
}

impl Scale {
    pub fn fit(rows: &[usize], value: impl Fn(usize) -> f64) -> Self {
        let mean = rows.iter().map(|&i| value(i)).sum::<f64>() / rows.len() as f64;
        let sd = (rows.iter().map(|&i| (value(i) - mean).powi(2)).sum::<f64>() / rows.len() as f64)
            .sqrt();
        let first = value(rows[0]);
        let constant = rows.iter().all(|&i| value(i) == first);
        Self {
            mean,
            sd: if constant { 1. } else { sd },
            constant,
        }
    }

    pub fn encode(self, v: f32) -> f32 {
        ((f64::from(v) - self.mean) / self.sd) as f32
    }

    pub fn decode(self, v: f32) -> f64 {
        f64::from(v) * self.sd + self.mean
    }
}

pub struct Partition {
    pub ids: Vec<usize>,
    pub x: Vec<f32>,
    pub y: Vec<f32>,
}

pub struct Prepared {
    pub parts: [Partition; 3],
    pub x_scale: Vec<Scale>,
    pub y_scale: Vec<Scale>,
    pub baseline: Vec<f64>,
    pub split_id: u64,
}

impl Prepared {
    pub fn new(data: &Dataset, seed: u64) -> io::Result<Self> {
        let mut groups = BTreeMap::<_, Vec<usize>>::new();
        for (i, row) in data.x.chunks_exact(data.d).enumerate() {
            let key = row
                .iter()
                .map(|&v| if v == 0. { 0 } else { v.to_bits() })
                .collect::<Vec<_>>();
            groups.entry(key).or_default().push(i);
        }
        let mut groups: Vec<_> = groups.into_values().collect();
        let mut rng = Rng(seed ^ 0x528dde13);
        rng.shuffle(&mut groups);
        let mut ids = [Vec::new(), Vec::new(), Vec::new()];
        let boundaries = [data.len() * 70 / 100, data.len() * 85 / 100];
        let mut offset = 0;
        for group in groups {
            let midpoint = offset + group.len() / 2;
            let part =
                usize::from(midpoint >= boundaries[0]) + usize::from(midpoint >= boundaries[1]);
            offset += group.len();
            ids[part].extend(group);
        }
        if ids.iter().any(Vec::is_empty) {
            return Err(invalid(
                "grouped split produced an empty partition; use a larger dataset",
            ));
        }
        rng.shuffle(&mut ids[0]);
        let x_scale = (0..data.d)
            .map(|j| Scale::fit(&ids[0], |i| data.x[i * data.d + j].into()))
            .collect::<Vec<_>>();
        let fitted_y = (0..data.o)
            .map(|j| Scale::fit(&ids[0], |i| data.y[i * data.o + j].into()))
            .collect::<Vec<_>>();
        let baseline = fitted_y.iter().map(|s| s.mean).collect();
        let y_scale = if data.image.is_some() {
            vec![
                Scale {
                    mean: 0.,
                    sd: 1.,
                    constant: false
                };
                data.o
            ]
        } else {
            fitted_y
        };
        let split_id = checksum(ids.iter().enumerate().flat_map(|(i, rows)| {
            rows.iter()
                .flat_map(move |&r| [i as u8].into_iter().chain((r as u64).to_le_bytes()))
        }));
        let parts = ids.map(|ids| {
            let x = encode_rows(&data.x, &x_scale, ids.iter().copied());
            let y = encode_rows(&data.y, &y_scale, ids.iter().copied());
            Partition { ids, x, y }
        });
        Ok(Self {
            parts,
            x_scale,
            y_scale,
            baseline,
            split_id,
        })
    }
}

pub fn encode_rows(
    values: &[f32],
    scales: &[Scale],
    rows: impl Iterator<Item = usize>,
) -> Vec<f32> {
    rows.flat_map(|r| {
        scales
            .iter()
            .enumerate()
            .map(move |(j, s)| s.encode(values[r * scales.len() + j]))
    })
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_inputs_do_not_leak_and_scales_fit_training_only() {
        let x: Vec<_> = (0..100).flat_map(|i| [(i / 2) as f32, 7.]).collect();
        let data = Dataset {
            name: "test",
            source: "fixture",
            checksum: 0,
            d: 2,
            o: 1,
            x,
            y: (0..100).map(|i| i as f32).collect(),
            image: None,
        };
        let prepared = Prepared::new(&data, 0).unwrap();
        let mut seen = [None; 50];
        for (i, part) in prepared.parts.iter().enumerate() {
            for &row in &part.ids {
                assert_eq!(*seen[row / 2].get_or_insert(i), i);
            }
        }
        assert!(seen.iter().all(Option::is_some));
        let train = &prepared.parts[0];
        let expected =
            train.ids.iter().map(|&i| f64::from(data.y[i])).sum::<f64>() / train.ids.len() as f64;
        assert_eq!(prepared.y_scale[0].mean, expected);
        assert!(prepared.x_scale[1].constant);
        assert!(
            prepared
                .parts
                .iter()
                .flat_map(|p| p.x.iter().skip(1).step_by(2))
                .all(|v| *v == 0.)
        );
        assert_eq!(prepared.split_id, Prepared::new(&data, 0).unwrap().split_id);
    }
}
