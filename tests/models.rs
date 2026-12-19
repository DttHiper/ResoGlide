use resoglide_core::{
    Result, cancel,
    models::{self, CATALOG},
    reset,
};
use std::{
    fs,
    io::{self, Read},
};

struct Interrupted;
impl Read for Interrupted {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
        Err(io::ErrorKind::ConnectionReset.into())
    }
}

#[test]
fn interrupted_cancelled_corrupt_and_oversize_leave_no_files() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let spec = &CATALOG[0];
    let result = models::install(spec, dir.path(), io::repeat(1).take(200000), |_| cancel());
    reset();
    assert_eq!(result.unwrap_err().to_string(), "Cancelled");
    let result = models::install(
        spec,
        dir.path(),
        io::repeat(1).take(100).chain(Interrupted),
        |_| {},
    );
    assert!(result.unwrap_err().is::<io::Error>());
    for size in [1, spec.bytes, spec.bytes + 1] {
        assert!(models::install(spec, dir.path(), io::repeat(0).take(size), |_| {}).is_err());
    }
    assert_eq!(fs::read_dir(dir.path())?.count(), 0);
    Ok(())
}

#[test]
fn read_buffer_stays_within_model_size_budget() -> Result<()> {
    let file = tempfile::NamedTempFile::new()?;
    let limit = CATALOG[0].bytes;
    file.as_file().set_len(limit)?;
    let bytes = resoglide_core::media::bounded(file.path(), limit)?;
    assert_eq!(bytes.len() as u64, limit);
    assert!(
        bytes.capacity() as u64 <= limit + 1,
        "allocated {} for {limit}",
        bytes.capacity()
    );
    Ok(())
}
