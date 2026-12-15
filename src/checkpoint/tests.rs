use super::*;
use std::io::Cursor;

fn fixture(model: TrainingModel, optimizer: Optimizer, loss: Loss) -> Checkpoint {
    let parameters = vec![
        -0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75,
    ];
    let moments = match optimizer {
        Optimizer::Sgd => 0,
        Optimizer::AdamW(_) if model == TrainingModel::FixedRbf => 6,
        Optimizer::AdamW(_) => parameters.len(),
    };
    Checkpoint {
        state: TrainingState {
            model,
            batch_size: 3,
            inputs: 2,
            hidden: 2,
            outputs: 2,
            loss,
            optimizer,
            parameters,
            first_moments: vec![-0.0; moments],
            second_moments: vec![f32::from_bits(1); moments],
            updates: 7,
        },
        features: vec!["feature one".into(), "Å".into()],
        input_means: vec![-0.0, -0.5],
        input_scales: vec![1.0, 2.0],
        target: match loss {
            Loss::Mse => Target::Regression {
                means: vec![6.25, 14.0],
                scales: vec![3.0, 0.5],
            },
            Loss::CrossEntropy => Target::Classification {
                classes: vec!["let".into(), "go".into()],
            },
        },
        seed: 0x3210_7654_ba98_fedc,
        next_epoch: 5,
        dataset_checksum: 0x1122_3344_5566_7788,
        split_id: 0xaaff_3322_eecc_6699,
        shuffle_version: SHUFFLE_VERSION,
        learning_rate: 0.01,
        best: Best {
            score: 0.125,
            epoch: 2,
        },
    }
}

fn checksummed(bytes: &mut [u8]) {
    let trailer = bytes.len() - 4;
    let crc = bytes[..trailer].iter().fold(u32::MAX, |crc, &byte| {
        (0..8).fold(crc ^ u32::from(byte), |crc, _| {
            (crc >> 1) ^ (0xedb8_8320 & (0u32.wrapping_sub(crc & 1)))
        })
    });
    bytes[trailer..].copy_from_slice(&(!crc).to_le_bytes());
}

#[test]
fn round_trip_preserves_bits_and_all_supported_tags() {
    for model in [
        TrainingModel::Mlp,
        TrainingModel::FixedRbf,
        TrainingModel::TrainableRbf,
    ] {
        for optimizer in [Optimizer::Sgd, Optimizer::AdamW(AdamW::default())] {
            for loss in [Loss::Mse, Loss::CrossEntropy] {
                let expected = fixture(model, optimizer, loss);
                let bytes = encode(&expected).unwrap();
                let actual = decode(&bytes).unwrap();
                assert_eq!(actual.state, expected.state);
                assert_eq!(actual.state.parameters[0].to_bits(), (-0.0f32).to_bits());
                assert_eq!(actual.input_means[0].to_bits(), (-0.0f64).to_bits());
                assert_eq!(actual.features, expected.features);
                assert_eq!(actual.best.epoch, expected.best.epoch);
                assert_eq!(actual.dataset_checksum, expected.dataset_checksum);
                assert_eq!(actual.split_id, expected.split_id);
                assert_eq!(encode(&actual).unwrap(), bytes);
            }
        }
    }
}

#[test]
fn v1_header_and_state_start_match_documented_layout() {
    let checkpoint = fixture(TrainingModel::FixedRbf, Optimizer::Sgd, Loss::CrossEntropy);
    let bytes = encode(&checkpoint).unwrap();
    assert_eq!(
        &bytes[..28],
        &[
            b'V', b'K', b'T', b'C', b'K', b'P', b'T', 0, 1, 0, 0, 0, 120, 0, 0, 0, 0, 0, 0, 0, 175,
            0, 0, 0, 0, 0, 0, 0,
        ]
    );
    assert_eq!(&bytes[28..32], &1u32.to_le_bytes()); // Fixed RBF
    assert_eq!(&bytes[32..40], &3u64.to_le_bytes()); // Batch size
    assert_eq!(&bytes[64..76], &[1, 0, 0, 0, 0, 0, 0, 0, 7, 0, 0, 0]); // CE, SGD, updates
    assert_eq!(&bytes[76..84], &12u64.to_le_bytes()); // Parameter count
    assert_eq!(&bytes[84..88], &(-0.0f32).to_le_bytes());
    let mut independently_checked = bytes.clone();
    checksummed(&mut independently_checked);
    assert_eq!(bytes, independently_checked);
}

#[test]
fn rejects_truncated_corrupted_unsupported_and_incompatible_files() {
    let checkpoint = fixture(
        TrainingModel::FixedRbf,
        Optimizer::AdamW(AdamW::default()),
        Loss::CrossEntropy,
    );
    let valid = encode(&checkpoint).unwrap();
    for prefix in 0..valid.len() {
        assert!(decode(&valid[..prefix]).is_err());
    }
    let mut bytes = valid.clone();
    bytes.push(0);
    assert!(matches!(
        decode(&bytes),
        Err(CheckpointError::InvalidFormat(_))
    ));

    let mut bytes = valid.clone();
    bytes[104] ^= 0x01;
    assert!(matches!(
        decode(&bytes),
        Err(CheckpointError::ChecksumMismatch)
    ));

    let mut bytes = valid.clone();
    bytes[8..12].copy_from_slice(&2u32.to_le_bytes());
    assert!(matches!(
        decode(&bytes),
        Err(CheckpointError::UnsupportedVersion(2))
    ));

    for (offset, replacement) in [
        (12, &u64::MAX.to_le_bytes()[..]), // Overflows the section sum.
        (32, &0u64.to_le_bytes()),         // Invalid zero batch size.
        (92, &u64::MAX.to_le_bytes()),     // Parameters cannot exceed the section.
        (148, &12u64.to_le_bytes()),       // Fixed RBF moments cannot include the frozen prefix.
        (100, &f32::NAN.to_le_bytes()),    // Non-finite parameter.
        (88, &0u32.to_le_bytes()),         // Nonzero moments with zero accepted updates.
        (188, &(-1.0f32).to_le_bytes()),   // Invalid negative second moment.
    ] {
        let mut bytes = valid.clone();
        bytes[offset..offset + replacement.len()].copy_from_slice(replacement);
        checksummed(&mut bytes);
        assert!(
            decode(&bytes).is_err(),
            "accepted invalid value at {offset}"
        );
        assert!(
            read_checkpoint(Cursor::new(&bytes), bytes.len(), false).is_err(),
            "inference accepted invalid value at {offset}"
        );
    }
}

#[test]
fn rejects_invalid_metadata_and_state_before_encoding() {
    let valid = || fixture(TrainingModel::FixedRbf, Optimizer::Sgd, Loss::CrossEntropy);
    let mut checkpoint = valid();
    checkpoint.target = Target::Regression {
        means: vec![0.0; 2],
        scales: vec![1.0; 2],
    };
    assert!(encode(&checkpoint).is_err());
    let mut checkpoint = valid();
    checkpoint.features[1] = checkpoint.features[0].clone();
    assert!(encode(&checkpoint).is_err());
    let mut checkpoint = valid();
    checkpoint.input_scales[0] = 0.0;
    assert!(encode(&checkpoint).is_err());
    let mut checkpoint = valid();
    checkpoint.best.epoch = checkpoint.next_epoch;
    assert!(encode(&checkpoint).is_err());
    let mut checkpoint = valid();
    checkpoint.shuffle_version += 1;
    assert!(encode(&checkpoint).is_err());
    let mut checkpoint = valid();
    checkpoint.state.parameters[4] = -1.0;
    assert!(matches!(
        encode(&checkpoint),
        Err(CheckpointError::InvalidState(_))
    ));
}

struct TestDir(PathBuf);

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn atomic_save_keeps_previous_file_on_failure_then_replaces_it() {
    let dir = TestDir(PathBuf::from(format!(
        ".vktensor-checkpoint-test-{}-{}",
        std::process::id(),
        TEMP_ID.fetch_add(1, Ordering::Relaxed)
    )));
    fs::create_dir(&dir.0).unwrap();
    let path = dir.0.join("checkpoint");
    let mut checkpoint = fixture(
        TrainingModel::TrainableRbf,
        Optimizer::AdamW(AdamW::default()),
        Loss::Mse,
    );
    save(&path, &checkpoint).unwrap();
    let before = fs::read(&path).unwrap();

    let result = replace(&path, |file| {
        file.write_all(&before[..80])?;
        Err(io::Error::other("simulated failure after a partial write").into())
    });
    assert!(matches!(result, Err(CheckpointError::Io(_))));
    assert_eq!(fs::read(&path).unwrap(), before);
    assert_eq!(load(&path).unwrap().state.updates, 7);

    checkpoint.state.updates = 8;
    checkpoint.state.parameters[3] = 42.0;
    save(&path, &checkpoint).unwrap();
    assert_eq!(load(&path).unwrap().state.updates, 8);
    let inference = load_for_inference(&path).unwrap();
    assert_eq!(inference.parameters, checkpoint.state.parameters);
    assert_eq!(inference.features, checkpoint.features);

    let blocked = dir.0.join("directory");
    fs::create_dir(&blocked).unwrap();
    assert!(matches!(
        save(&blocked, &checkpoint),
        Err(CheckpointError::Io(_))
    ));
    assert!(blocked.is_dir());
    assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 2);
}
