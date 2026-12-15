use crate::m2_data::{Dataset, Partition, Prepared, Rng, Scale, checksum, encode_rows, invalid};
use std::{collections::BTreeMap, fs, io, path::Path};
use vktensor::{Loss, checkpoint::Target};

const IRIS: [&str; 4] = [
    "sepal_length_cm",
    "sepal_width_cm",
    "petal_length_cm",
    "petal_width_cm",
];
const SPECIES: [&str; 3] = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"];
const CONCRETE: [&str; 8] = [
    "cement_kg_m3",
    "blast_furnace_slag_kg_m3",
    "fly_ash_kg_m3",
    "water_kg_m3",
    "superplasticizer_kg_m3",
    "coarse_aggregate_kg_m3",
    "fine_aggregate_kg_m3",
    "age_days",
];

pub struct Data {
    pub raw: Dataset,
    pub features: &'static [&'static str],
    pub classes: &'static [&'static str],
    pub labels: Vec<u32>,
}

pub struct Split {
    pub prepared: Prepared,
    pub target: Target,
    pub class_counts: [Vec<u64>; 3],
}

pub fn parse_features(line: &str, width: usize) -> io::Result<Vec<f32>> {
    let fields = line
        .split(',')
        .map(|s| s.trim().trim_matches('"').parse::<f32>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(invalid)?;
    if fields.len() != width || fields.iter().any(|v| !v.is_finite()) {
        return Err(invalid(format!("expected {width} finite numeric columns")));
    }
    Ok(fields)
}

impl Data {
    pub fn load(name: &str, path: Option<&Path>) -> io::Result<Self> {
        match (name, path) {
            ("iris", Some(path)) => Self::iris(&fs::read(path)?),
            ("concrete", Some(path)) => Ok(Self {
                raw: Dataset::tabular("concrete", path)?,
                features: &CONCRETE,
                classes: &[],
                labels: vec![],
            }),
            ("smoke" | "smoke-regression", None) => {
                let classifies = name == "smoke";
                let x: Vec<_> = (0..45)
                    .flat_map(|i| [(i / 15) as f32 * 3. + (i % 15) as f32 * 0.1, (i % 4) as f32])
                    .collect();
                let (y, labels): (Vec<f32>, Vec<u32>) = if classifies {
                    (vec![], (0..45).map(|i| i / 15).collect())
                } else {
                    (
                        x.as_chunks::<2>()
                            .0
                            .iter()
                            .map(|p| 3. * p[0] - p[1] + 7.)
                            .collect(),
                        vec![],
                    )
                };
                let digest = checksum(
                    x.iter()
                        .chain(&y)
                        .flat_map(|v| v.to_le_bytes())
                        .chain(labels.iter().flat_map(|v| v.to_le_bytes())),
                );
                Ok(Self {
                    raw: Dataset {
                        name: if classifies {
                            "smoke"
                        } else {
                            "smoke-regression"
                        },
                        source: "vktensor-m3-generated-v1",
                        checksum: digest,
                        d: 2,
                        o: if classifies { 3 } else { 1 },
                        x,
                        y,
                        image: None,
                    },
                    features: &["x1", "x2"],
                    classes: if classifies {
                        &["low", "medium", "high"]
                    } else {
                        &[]
                    },
                    labels,
                })
            }
            ("iris" | "concrete", None) => Err(invalid(format!("{name} requires --data FILE"))),
            ("smoke" | "smoke-regression", Some(_)) => {
                Err(invalid("smoke fixtures take no --data"))
            }
            _ => Err(invalid(format!("unknown dataset {name}"))),
        }
    }

    fn iris(bytes: &[u8]) -> io::Result<Self> {
        let text = std::str::from_utf8(bytes).map_err(invalid)?;
        let mut x = Vec::new();
        let mut labels = Vec::new();
        for (i, line) in text.trim_matches(char::is_whitespace).lines().enumerate() {
            let (values, class) = line
                .rsplit_once(',')
                .ok_or_else(|| invalid(format!("Iris row {}: missing class", i + 1)))?;
            x.extend(
                parse_features(values, IRIS.len())
                    .map_err(|error| invalid(format!("Iris row {}: {error}", i + 1)))?,
            );
            labels.push(
                SPECIES
                    .iter()
                    .position(|&name| name == class.trim())
                    .ok_or_else(|| invalid(format!("Iris row {}: unknown class", i + 1)))?
                    as u32,
            );
        }
        if labels.len() != 150 || (0..3).any(|c| labels.iter().filter(|&&id| id == c).count() != 50)
        {
            return Err(invalid("expected all 150 Iris rows, 50 per species"));
        }
        Ok(Self {
            raw: Dataset {
                name: "iris",
                source: "UCI Iris (53)",
                checksum: checksum(bytes.iter().copied()),
                d: IRIS.len(),
                o: SPECIES.len(),
                x,
                y: vec![],
                image: None,
            },
            features: &IRIS,
            classes: &SPECIES,
            labels,
        })
    }

    pub fn loss(&self) -> Loss {
        if self.classes.is_empty() {
            Loss::Mse
        } else {
            Loss::CrossEntropy
        }
    }

    pub fn split(&self, seed: u64) -> io::Result<Split> {
        if self.classes.is_empty() {
            let prepared = Prepared::new(&self.raw, seed)?;
            let target = Target::Regression {
                means: prepared.y_scale.iter().map(|s| s.mean).collect(),
                scales: prepared.y_scale.iter().map(|s| s.sd).collect(),
            };
            return Ok(Split {
                prepared,
                target,
                class_counts: Default::default(),
            });
        }

        let mut groups = BTreeMap::<_, Vec<usize>>::new();
        let classes = self.classes.len();
        let mut totals = vec![0_i64; classes];
        for (i, row) in self.raw.x.chunks_exact(self.raw.d).enumerate() {
            let key: Vec<_> = row
                .iter()
                .map(|&v| if v == 0. { 0 } else { v.to_bits() })
                .collect();
            groups.entry(key).or_default().push(i);
            totals[self.labels[i] as usize] += 1;
        }
        let mut rng = Rng(seed ^ 0x528dde13);
        let mut groups: Vec<_> = groups.into_values().collect();
        rng.shuffle(&mut groups);
        groups.sort_by_key(|rows| std::cmp::Reverse(rows.len()));
        let targets = totals
            .into_iter()
            .map(|total| {
                [
                    total * 70 / 100,
                    total * 85 / 100 - total * 70 / 100,
                    total - total * 85 / 100,
                ]
            })
            .collect::<Vec<_>>();
        let mut ids = [vec![], vec![], vec![]];
        let mut counts = [vec![0_i64; classes], vec![0; classes], vec![0; classes]];
        for rows in groups {
            let mut group_counts = vec![0_i64; classes];
            for &id in &rows {
                group_counts[self.labels[id] as usize] += 1;
            }
            // Choose the partition with the smallest increase in squared class-count error.
            let part = (0..3)
                .min_by_key(|&p| {
                    (0..classes)
                        .map(|c| {
                            let g = group_counts[c];
                            g * (2 * (counts[p][c] - targets[c][p]) + g)
                        })
                        .sum::<i64>()
                })
                .unwrap();
            for (count, n) in counts[part].iter_mut().zip(group_counts) {
                *count += n;
            }
            ids[part].extend(rows);
        }
        if counts.iter().flatten().any(|&count| count == 0) {
            return Err(invalid(
                "grouped stratified split must contain every class in each partition",
            ));
        }
        rng.shuffle(&mut ids[0]);
        let x_scale = (0..self.raw.d)
            .map(|j| Scale::fit(&ids[0], |i| self.raw.x[i * self.raw.d + j].into()))
            .collect::<Vec<_>>();
        let split_id = checksum(ids.iter().enumerate().flat_map(|(part, rows)| {
            rows.iter()
                .flat_map(move |&row| [part as u8].into_iter().chain((row as u64).to_le_bytes()))
        }));
        let parts = ids.map(|ids| Partition {
            x: encode_rows(&self.raw.x, &x_scale, ids.iter().copied()),
            y: vec![],
            ids,
        });
        Ok(Split {
            prepared: Prepared {
                parts,
                x_scale,
                y_scale: vec![],
                baseline: vec![],
                split_id,
            },
            target: Target::Classification {
                classes: self.classes.iter().map(|&s| s.to_owned()).collect(),
            },
            class_counts: counts.map(|class| class.into_iter().map(|n| n as u64).collect()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stratification_keeps_even_cross_class_duplicates_together() {
        let mut data = Data::load("smoke", None).unwrap();
        let duplicate = data.raw.x[0..2].to_vec();
        data.raw.x[30..32].copy_from_slice(&duplicate);
        for seed in 0..5 {
            let split = data.split(seed).unwrap();
            let partitions = &split.prepared.parts;
            let owner = |id| partitions.iter().position(|p| p.ids.contains(&id)).unwrap();
            assert_eq!(owner(0), owner(15));
            assert_eq!(partitions.iter().map(|p| p.ids.len()).sum::<usize>(), 45);
            assert!(
                split
                    .class_counts
                    .iter()
                    .all(|counts| counts.iter().all(|n| *n > 0))
            );
            assert_eq!(
                split.prepared.split_id,
                data.split(seed).unwrap().prepared.split_id
            );
            let train = &partitions[0];
            let mean = train
                .ids
                .iter()
                .map(|&r| f64::from(data.raw.x[2 * r]))
                .sum::<f64>()
                / train.ids.len() as f64;
            assert_eq!(mean, split.prepared.x_scale[0].mean);
        }
    }

    #[test]
    fn external_data_never_falls_back_to_fixture() {
        assert!(Data::load("iris", None).is_err());
        assert!(Data::load("concrete", None).is_err());
        assert!(Data::iris(b"1,2,3,4,Iris-setosa\n").is_err());
        assert!(parse_features("1,2,nan,4", 4).is_err());
    }
}
