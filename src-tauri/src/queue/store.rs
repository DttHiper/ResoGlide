//! The lock belongs to the application instance, never to a replaceable JSON file.
use super::*;
use sha2::{Digest, Sha256};
use std::{collections::HashSet, fs, io::Write};

const LIMIT: u64 = 2 << 20;
const BAD: &str = "queue_corrupt:";
const IO: &str = "queue_io:";
const FUTURE: &str = "queue_schema:";

pub(super) struct Store {
    path: PathBuf,
    _lock: File,
}

#[derive(Serialize, Deserialize)]
struct Entry {
    id: u32,
    attempt: u32,
    path: PathBuf,
    digest: [u8; 32],
    custom: bool,
    settings: Settings,
    interrupted: bool,
}

#[derive(Serialize, Deserialize)]
struct Data {
    shared: Settings,
    destination: Option<PathBuf>,
    jobs: Vec<Entry>,
}

#[derive(Serialize, Deserialize)]
struct Snapshot {
    schema: u32,
    checksum: [u8; 32],
    data: Data,
}

fn checksum(data: &Data) -> Reply<[u8; 32]> {
    Ok(Sha256::digest(serde_json::to_vec(data).map_err(|_| IO)?).into())
}

impl Store {
    fn open(dir: PathBuf) -> Reply<Self> {
        fs::create_dir_all(&dir).map_err(|_| IO)?;
        let lock = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir.join("queue.lock"))
            .map_err(|_| IO)?;
        lock.try_lock().map_err(|e| match e {
            std::fs::TryLockError::WouldBlock => "queue_locked:",
            _ => IO,
        })?;
        Ok(Self {
            path: dir.join("queue.json"),
            _lock: lock,
        })
    }

    fn read(&self) -> Reply<Option<Data>> {
        match self.path.symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Ok(m) if m.is_file() && m.len() > LIMIT => return Err(BAD.into()),
            Ok(m) if m.is_file() => (),
            _ => return Err(IO.into()),
        }
        let bytes = resoglide_core::media::bounded(&self.path, LIMIT).map_err(|_| IO)?;
        #[derive(Deserialize)]
        struct Header {
            schema: u32,
        }
        if serde_json::from_slice::<Header>(&bytes)
            .map_err(|_| BAD)?
            .schema
            != 1
        {
            return Err(FUTURE.into());
        }
        let snap: Snapshot = serde_json::from_slice(&bytes).map_err(|_| BAD)?;
        let data = snap.data;
        let mut ids = HashSet::new();
        let mut paths = HashSet::new();
        if data.jobs.len() > 100
            || data.shared.batch_spec().is_err()
            || data.destination.as_ref().is_some_and(|p| !p.is_absolute())
            || data.jobs.iter().any(|j| {
                j.id == 0
                    || !ids.insert(j.id)
                    || !j.path.is_absolute()
                    || j.path.file_name().is_none()
                    || !paths.insert(&j.path)
                    || j.settings.batch_spec().is_err()
            })
            || checksum(&data)? != snap.checksum
        {
            return Err(BAD.into());
        }
        Ok(Some(data))
    }

    fn archive(&self) -> Reply<()> {
        if self.read().err().as_deref() != Some(BAD) {
            return Err(IO.into());
        }
        let stamp = history::now();
        for index in 0..100 {
            let backup = self
                .path
                .with_file_name(format!("queue-{stamp}-{index}.broken"));
            match fs::hard_link(&self.path, backup) {
                Ok(()) => return fs::remove_file(&self.path).map_err(|_| IO.into()),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(_) => break,
            }
        }
        Err(IO.into())
    }

    fn write(&self, data: Data) -> Reply<()> {
        let snap = Snapshot {
            schema: 1,
            checksum: checksum(&data)?,
            data,
        };
        let bytes = serde_json::to_vec(&snap).map_err(|_| IO)?;
        if bytes.len() as u64 > LIMIT {
            return Err(IO.into());
        }
        let dir = self.path.parent().unwrap();
        let mut tmp = tempfile::NamedTempFile::new_in(dir).map_err(|_| IO)?;
        tmp.write_all(&bytes).map_err(|_| IO)?;
        tmp.as_file().sync_all().map_err(|_| IO)?;
        tmp.persist(&self.path).map_err(|_| IO)?;
        #[cfg(unix)]
        if let Ok(parent) = File::open(dir) {
            let _ = parent.sync_all();
        }
        Ok(())
    }
}

fn instances(dir: &Path, create: bool) -> Option<File> {
    let file = dir.join("instances.lock");
    if !dir.symlink_metadata().is_ok_and(|m| m.is_dir())
        || file.symlink_metadata().is_ok_and(|m| !m.is_file())
    {
        return None;
    }
    File::options()
        .read(true)
        .write(true)
        .create(create)
        .truncate(false)
        .open(file)
        .ok()
}

impl Queue {
    // Announce before accepting work. If another process already reserved
    // sleep, do not start media operations until its submission returns.
    pub(crate) fn register_instance(&mut self, dir: &Path) {
        if fs::create_dir_all(dir).is_ok()
            && let Some(file) = instances(dir, true)
            && file.lock_shared().is_ok()
        {
            self.instance = Some(Arc::new(file));
        }
    }

    // The sole batch owner checks for peers without upgrading an existing
    // lock. Closing either process releases its locks, even after a crash.
    pub(crate) fn sleep_lock(&self) -> Option<File> {
        let dir = self.store.as_ref()?.path.parent()?;
        let file = instances(dir, false)?;
        file.try_lock().ok()?;
        Some(file)
    }

    pub(crate) fn load(dir: PathBuf, lib: &Library) -> Reply<Self> {
        let store = Arc::new(Store::open(dir)?);
        let mut q = Self {
            store: Some(store.clone()),
            ..Self::default()
        };
        let data = match store.read() {
            Ok(Some(data)) => data,
            Ok(None) => return Ok(q),
            Err(e) if e == BAD => {
                q.problem = Some(e);
                return Ok(q);
            }
            Err(e) => return Err(e),
        };
        resoglide_core::reset();
        q.shared = data.shared;
        q.destination = data.destination;
        q.version = 1;
        for row in data.jobs {
            q.next = q.next.max(row.id);
            let mut j = Job::inspect(row.id, row.path, row.settings.clone());
            j.custom = row.custom;
            j.attempt = row.attempt;
            if row.interrupted {
                j.finish(Failed, "queue_interrupted:".into());
            } else if j.state == Pending {
                if j.digest != Some(row.digest) {
                    j.finish(Failed, "batch_changed:".into());
                } else {
                    j.configure(row.settings, row.custom, lib)?;
                }
            }
            j.digest = Some(row.digest);
            j.review = j.state == Failed;
            q.jobs.push(j);
        }
        q.recovered = !q.jobs.is_empty();
        Ok(q)
    }

    pub(super) fn available(&self) -> Reply<()> {
        if let Some(e) = &self.problem {
            return Err(e.clone());
        }
        Ok(())
    }

    pub(super) fn save(&self) -> Reply<()> {
        self.available()?;
        let Some(store) = &self.store else {
            return Ok(());
        };
        let mut jobs = Vec::new();
        for j in &self.jobs {
            if !j.stopping && (j.review || matches!(j.state, Pending | Processing)) {
                jobs.push(Entry {
                    id: j.id,
                    path: j.path.clone(),
                    digest: j.digest.ok_or(IO)?,
                    attempt: j.attempt,
                    custom: j.custom,
                    settings: j.settings.clone(),
                    interrupted: j.state == Processing || j.error == "queue_interrupted:",
                });
            }
        }
        store.write(Data {
            shared: self.shared.clone(),
            destination: self.destination.clone(),
            jobs,
        })
    }

    pub(super) fn change(&mut self, f: impl FnOnce(&mut Self) -> Reply<()>) -> Reply<()> {
        self.available()?;
        let mut next = self.clone();
        f(&mut next)?;
        next.save()?;
        if next.jobs.iter().any(|j| j.stopping) && !self.jobs.iter().any(|j| j.stopping) {
            resoglide_core::cancel();
        }
        next.unsaved = false;
        next.recovered &= next.jobs.iter().any(|j| j.review || j.state == Pending);
        *self = next;
        Ok(())
    }

    pub(super) fn reset_corrupt(&mut self) -> Reply<()> {
        if self.problem.as_deref() != Some(BAD) {
            return Err("batch_changed:".into());
        }
        self.store.as_ref().ok_or(IO)?.archive()?;
        self.problem = None;
        Ok(())
    }
}
