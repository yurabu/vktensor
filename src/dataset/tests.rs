use super::*;
use std::{
    fs::{self, File},
    io::Write,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = Path::new("src").join("dataset").join(format!(
            "fixture-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn csv(&self, text: &str) -> PathBuf {
        let path = self.0.join("data.csv");
        fs::write(&path, text).unwrap();
        path
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn schema() -> Schema {
    Schema {
        header: false,
        features: vec![Column::Index(1), Column::Index(0)],
        target: Column::Index(2),
        task: Task::Regression,
    }
}

fn collect(
    data: &Dataset,
    split: Split,
    chunk: usize,
    order: Order,
) -> Vec<(usize, Vec<f32>, f32)> {
    let mut out = Vec::new();
    data.visit(split, chunk, order, |id, x, y| {
        out.push((id, x.to_vec(), y));
        Ok(())
    })
    .unwrap();
    out
}

#[test]
fn training_shards_preserve_transforms_and_reject_id_overlap() {
    let fixture = Fixture::new();
    let file = fixture.0.join("parent.csv");
    fs::write(
        &file,
        "x,label,id,group\n0,a,1,1\n2,b,2,2\n4,a,3,3\n6,b,4,4",
    )
    .unwrap();
    let make_parent = || {
        Dataset::csv(
            &file,
            Schema {
                header: true,
                features: vec![Column::Name("x".into())],
                target: Column::Name("label".into()),
                task: Task::Classification(vec!["b".into(), "a".into()]),
            },
            Partition::Counts([2, 1, 1]),
        )
        .unwrap()
    };
    let extend = |data: Dataset, path: PathBuf, budget| {
        data.with_training_shards(
            &[path],
            Column::Name("id".into()),
            Some(Column::Name("group".into())),
            budget,
        )
    };
    for (text, expected) in [
        ("x,label,id,group\n9,a,3,5", "duplicate example"),
        ("x,label,id,group\n9,a,5,3", "group overlaps"),
        ("x,label,id,group\n9,c,5,5", "unknown class"),
        ("x,label,id,group\n9,a,,5", "missing fields"),
        ("x,label,group,id\n9,a,5,5", "shard header"),
    ] {
        assert!(
            extend(make_parent(), fixture.csv(text), 4096)
                .unwrap_err()
                .to_string()
                .contains(expected)
        );
    }
    let path = fixture.csv("x,label,id,group\n9,a,5,1\n11,b,6,6");
    assert!(matches!(
        extend(make_parent(), path.clone(), 0),
        Err(Error::ResourceLimit(_))
    ));
    let parent = make_parent();
    let held = collect(&parent, Split::Validation, 1, Order::Sequential);
    let child = extend(parent, path.clone(), 4096).unwrap();
    assert_eq!(child.counts, [4, 1, 1]);
    assert_eq!(child.means, [1.]);
    assert_eq!(child.scales, [1.]);
    assert_eq!(
        collect(&child, Split::Validation, 1, Order::Sequential),
        held
    );
    assert_eq!(
        collect(&child, Split::Train, 3, Order::Sequential),
        [
            (0, vec![-1.], 1.),
            (1, vec![1.], 0.),
            (4, vec![8.], 1.),
            (5, vec![10.], 0.)
        ]
    );
    assert!(
        extend(child, path, 4096)
            .unwrap_err()
            .to_string()
            .contains("duplicate example")
    );
}

#[test]
fn csv_and_memory_agree_and_fit_training_only() {
    let fixture = Fixture::new();
    let schema = Schema {
        header: true,
        features: vec![Column::Name("b".into()), Column::Name("a".into())],
        target: Column::Name("label".into()),
        task: Task::Classification(vec![]),
    };
    let split = Partition::Counts([2, 1, 1]);
    let text = "a,b,label\r\n1,4,z\r\n3,4,\"a,b\"\r\n7,8,z\r\n9,1,z";
    let path = fixture.csv(text);
    let data = Dataset::csv(&path, schema.clone(), split).unwrap();
    let rows = [
        ["a", "b", "label"],
        ["1", "4", "z"],
        ["3", "4", "a,b"],
        ["7", "8", "z"],
        ["9", "1", "z"],
    ]
    .map(|row| row.map(String::from).to_vec())
    .to_vec();
    let memory = Dataset::rows(rows, schema.clone(), split).unwrap();
    assert_eq!(data.features, ["b", "a"]);
    assert_eq!(data.classes, ["a,b", "z"]);
    assert_eq!(data.class_counts, [vec![1, 1], vec![0, 1], vec![0, 1]]);
    assert_eq!(data.means, [4., 2.]);
    assert_eq!(data.scales, [1., 1.]);
    assert_eq!(memory.fingerprint, data.fingerprint);
    assert_eq!(memory.split_id, data.split_id);
    for part in [Split::Train, Split::Validation, Split::Test] {
        assert_eq!(
            collect(&data, part, 1, Order::Sequential),
            collect(&memory, part, 10, Order::Sequential)
        );
    }
    assert_eq!(
        collect(&data, Split::Validation, 1, Order::Sequential),
        [(2, vec![4., 5.], 1.)]
    );
    fixture.csv(&text.replace("7,8", "2,1"));
    let changed = Dataset::csv(path, schema, split).unwrap();
    assert_eq!(data.means, changed.means);
    assert_eq!(data.scales, changed.scales);
    assert_ne!(changed.fingerprint, data.fingerprint);
    assert!(
        data.visit(Split::Validation, 1, Order::Sequential, |_, _, _| Ok(()))
            .is_err()
    );
}

#[test]
fn seeded_schedule_and_chunk_tails() {
    let fixture = Fixture::new();
    let path = fixture.csv(&(0..40).map(|i| format!("{i},2,{i}\n")).collect::<String>());
    let data = Dataset::csv(&path, schema(), Partition::Seeded(5)).unwrap();
    let other = Dataset::csv(&path, schema(), Partition::Seeded(6)).unwrap();
    assert_eq!(data.fingerprint, other.fingerprint);
    assert_ne!(data.split_id, other.split_id);
    assert_eq!(data.counts, [28, 6, 6]);
    let shuffled = Order::ChunkShuffle { seed: 42, epoch: 3 };
    let mut all = Vec::new();
    for part in [Split::Train, Split::Validation, Split::Test] {
        let seq = collect(&data, part, 7, Order::Sequential);
        assert!(seq.windows(2).all(|pair| pair[0].0 < pair[1].0));
        assert!(seq.iter().all(|(id, _, y)| *id as f32 == *y));
        all.extend(seq.iter().map(|r| r.0));
        for chunk in [1, 3, 4, 5, 100] {
            assert_eq!(seq, collect(&data, part, chunk, Order::Sequential));
            let mut rows = collect(&data, part, chunk, shuffled);
            assert_eq!(rows, collect(&data, part, chunk, shuffled));
            for block in rows.chunks_mut(chunk) {
                block.sort_by_key(|r| r.0);
            }
            assert_eq!(seq, rows);
        }
    }
    all.sort_unstable();
    assert_eq!(all, (0..40).collect::<Vec<_>>());
    assert_ne!(
        collect(&data, Split::Train, 5, shuffled),
        collect(
            &data,
            Split::Train,
            5,
            Order::ChunkShuffle { seed: 42, epoch: 4 }
        )
    );
    assert!(data.host_bytes(usize::MAX).is_err());
    assert!(
        data.visit(Split::Train, 0, shuffled, |_, _, _| Ok(()))
            .is_err()
    );
    let err = data.visit(Split::Train, 2, shuffled, |_, _, _| {
        Err(Error::Data("sink".into()))
    });
    assert!(matches!(err, Err(Error::Data(s)) if s == "sink"));
    fs::remove_file(path).unwrap();
    assert!(
        data.visit(Split::Train, 2, shuffled, |_, _, _| Ok(()))
            .is_err()
    );
}

#[test]
fn bounded_file_buffers_do_not_depend_on_row_count() {
    let fixture = Fixture::new();
    let bytes = |chunks: usize| {
        let path = fixture.csv(&"1,2,3\n".repeat(chunks * 16 + 2));
        let data = Dataset::csv(path, schema(), Partition::Counts([chunks * 16, 1, 1])).unwrap();
        let mut n = 0;
        data.visit(
            Split::Train,
            16,
            Order::ChunkShuffle { seed: 1, epoch: 2 },
            |_, _, _| {
                n += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(n, chunks * 16);
        data.host_bytes(16).unwrap()
    };
    assert_eq!(bytes(10), bytes(100));
}

#[test]
fn rejects_bad_schema_fields_lengths_and_unknown_labels() {
    let fixture = Fixture::new();
    let split = Partition::Counts([2, 1, 1]);
    for bad in ["1,2", "1,,2", "NaN,2,3", "1,2,inf", "1,2,\"3"] {
        let path = fixture.csv(&format!("1,2,3\n{bad}\n1,2,3\n1,2,3"));
        let error = Dataset::csv(path, schema(), split).unwrap_err().to_string();
        assert!(
            error.contains("data.csv row 2") && error.contains("column"),
            "{error}"
        );
    }
    let path = fixture.csv("1,2,0\n1,2,1\n1,2,2\n1,2,0");
    let mut schema = schema();
    schema.task = Task::Classification(Vec::new());
    let error = Dataset::csv(&path, schema.clone(), split)
        .unwrap_err()
        .to_string();
    assert!(error.contains("row 3, column 3: unknown class"), "{error}");
    schema.features.push(Column::Index(2));
    assert!(Dataset::csv(path, schema, split).is_err());
}

#[test]
fn higgs_parses_scientific_binary_labels_and_preserves_official_offsets() {
    let fixture = Fixture::new();
    let text: String = (0..6)
        .map(|i| format!("{}.0e+00,{}{i}\n", i % 2, "2,".repeat(27)))
        .collect();
    let path = fixture.csv(&text);
    assert!(Dataset::higgs(&path).is_err()); // not the full official file
    let data = table::prepare(
        table::Input::File(path),
        Schema {
            header: false,
            features: (1..29).map(Column::Index).collect(),
            target: Column::Index(0),
            task: Task::Classification(vec!["0".into(), "1".into()]),
        },
        Partition::Counts([4, 1, 1]),
        Some(2),
    )
    .unwrap();
    assert_eq!(data.means[27], 0.5);
    assert_eq!(collect(&data, Split::Train, 1, Order::Sequential).len(), 2);
    assert_eq!(data.class_counts, [vec![1, 1], vec![1, 0], vec![0, 1]]);
    let row = &collect(&data, Split::Test, 2, Order::Sequential)[0];
    assert_eq!((row.0, row.1[27], row.2), (5, 9., 1.));
}

#[test]
fn idx_validates_files_stratifies_and_scales_pixels() {
    let fixture = Fixture::new();
    for (prefix, count) in [("train", 60_000u32), ("t10k", 10_000)] {
        let mut images =
            File::create(fixture.0.join(format!("{prefix}-images-idx3-ubyte"))).unwrap();
        for header in [2051, count, 28, 28] {
            images.write_all(&header.to_be_bytes()).unwrap();
        }
        images.write_all(&[0, 255]).unwrap();
        images.set_len(16 + u64::from(count) * 784).unwrap();
        let mut labels =
            File::create(fixture.0.join(format!("{prefix}-labels-idx1-ubyte"))).unwrap();
        for header in [2049, count] {
            labels.write_all(&header.to_be_bytes()).unwrap();
        }
        labels
            .write_all(&(0..10).cycle().take(count as usize).collect::<Vec<u8>>())
            .unwrap();
    }
    let data = Dataset::mnist(&fixture.0, 42).unwrap();
    assert_eq!(
        data.class_counts,
        [vec![5500; 10], vec![500; 10], vec![1000; 10]]
    );
    let mut n = 0;
    data.visit(Split::Test, 8, Order::Sequential, |id, x, y| {
        if n == 0 {
            assert_eq!(&x[..2], &[0., 1.]);
        }
        assert_eq!(id, 60_000 + n);
        assert_eq!(y, (n % 10) as f32);
        n += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(n, 10_000);
    let labels = fixture.0.join("train-labels-idx1-ubyte");
    let mut bytes = fs::read(&labels).unwrap();
    bytes[8] = 10;
    fs::write(&labels, &bytes).unwrap();
    assert!(
        Dataset::mnist(&fixture.0, 42)
            .unwrap_err()
            .to_string()
            .contains("invalid digit")
    );
    bytes[0] = 1;
    fs::write(&labels, &bytes).unwrap();
    assert!(
        Dataset::mnist(&fixture.0, 42)
            .unwrap_err()
            .to_string()
            .contains("magic")
    );
}
