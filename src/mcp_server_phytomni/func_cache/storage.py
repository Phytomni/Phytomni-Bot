# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""SQLite-based cache storage with WAL mode for concurrency.

Classes: Storage.
"""

import contextlib
import json
import logging
import os
import sqlite3
import threading
import time
from pathlib import Path

from .exceptions import StorageError

logger = logging.getLogger(__name__)


class Storage:
    """SQLite-backed cache storage with process-safe connection management.

    This class manages cache entries, metadata, and locks using SQLite with
    WAL journal mode for improved concurrency. It uses thread-local connections
    and supports cross-process lock cleanup.

    Class Attributes:
        _instances: Singleton instances keyed by database path.
        _instances_lock: Class-level lock for instance creation.
        _connections: Process-wide registry of thread-local connections.
        _connections_lock: Class-level lock for connection registration.

    Instance Attributes:
        db_path: Absolute path to the SQLite database file.
        _local: Thread-local connection storage.
        _pid: Process ID at connection creation.
    """

    _instances: dict[str, "Storage"] = {}
    _instances_lock = threading.Lock()
    _connections: dict[int, tuple["Storage", sqlite3.Connection]] = {}
    _connections_lock = threading.Lock()

    @classmethod
    def get_instance(cls, db_path):
        """Get or create a Storage singleton for the given database path.

        Args:
            db_path: SQLite database path for the cache store.

        Returns:
            Shared `Storage` instance for the resolved path.
        """
        db_path = str(Path(db_path).resolve())
        with cls._instances_lock:
            if db_path not in cls._instances:
                cls._instances[db_path] = cls(db_path)
            return cls._instances[db_path]

    @classmethod
    def close_all(cls):
        """Close every registered storage connection in this process."""
        with cls._instances_lock:
            instances = tuple(cls._instances.values())
        for storage in instances:
            storage.close()

        with cls._connections_lock:
            connections = tuple(
                connection for _, connection in cls._connections.values()
            )
            cls._connections.clear()
        for connection in connections:
            try:
                connection.close()
            except sqlite3.Error as exc:
                logger.warning("Failed to close cache connection: %s", exc)

    def __init__(self, db_path):
        """Initialize storage with the given database path."""
        self.db_path = db_path
        self._local = threading.local()
        self._pid = os.getpid()
        parent = Path(self.db_path).parent
        try:
            parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise StorageError(f"Failed to create cache directory: {e}") from e
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        """Get or create a thread-local database connection."""
        current_pid = os.getpid()
        if current_pid != self._pid:
            self._pid = current_pid
            self._local = threading.local()

        conn = getattr(self._local, "conn", None)
        if conn is not None:
            with self._connections_lock:
                is_registered = id(conn) in self._connections
            if is_registered:
                return conn
            self._local.conn = None
            conn = None

        if conn is None:
            try:
                conn = sqlite3.connect(
                    self.db_path,
                    timeout=10,
                    isolation_level=None,
                    check_same_thread=False,
                )
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.execute("PRAGMA cache_size=-8000")
                conn.execute("PRAGMA busy_timeout=5000")
                self._local.conn = conn
                with self._connections_lock:
                    self._connections[id(conn)] = (self, conn)
            except sqlite3.Error as e:
                if conn is not None:
                    with contextlib.suppress(sqlite3.Error):
                        conn.close()
                raise StorageError(f"Failed to connect to SQLite: {e}") from e
        assert conn is not None
        return conn

    def _init_db(self):
        """Create cache tables if they do not exist."""
        conn = self._get_conn()
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS cache_entries ("
                "  func_id    TEXT NOT NULL,"
                "  key_hash   TEXT NOT NULL,"
                "  value      BLOB NOT NULL,"
                "  expires_at REAL,"
                "  PRIMARY KEY (func_id, key_hash)"
                ")"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS cache_locks ("
                "  func_id   TEXT NOT NULL,"
                "  key_hash  TEXT NOT NULL,"
                "  owner     TEXT NOT NULL,"
                "  locked_at REAL NOT NULL,"
                "  PRIMARY KEY (func_id, key_hash)"
                ")"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS cache_meta ("
                "  func_id    TEXT PRIMARY KEY,"
                "  key_params TEXT NOT NULL,"
                "  compress   INTEGER NOT NULL DEFAULT 0,"
                "  created_at REAL NOT NULL"
                ")"
            )
        except sqlite3.Error as e:
            raise StorageError(f"Failed to initialize database: {e}") from e

    # ────────── cache_entries ────────── #

    def get(self, func_id, key_hash):
        """Retrieve a cached value, returning None if not found or expired.

        Args:
            func_id: Fully qualified cached function identifier.
            key_hash: Cache key hash for one invocation.

        Returns:
            Raw cached bytes, or None when no live entry exists.

        Raises:
            StorageError: If SQLite read operations fail.
        """
        try:
            conn = self._get_conn()
            cursor = conn.execute(
                "SELECT value, expires_at FROM cache_entries "
                "WHERE func_id=? AND key_hash=?",
                (func_id, key_hash),
            )
            row = cursor.fetchone()
            if row is None:
                return None
            value, expires_at = row
            if expires_at is not None and expires_at < time.time():
                conn.execute(
                    "DELETE FROM cache_entries WHERE func_id=? AND key_hash=?",
                    (func_id, key_hash),
                )
                return None
            return value
        except sqlite3.Error as e:
            raise StorageError(f"Failed to read cache: {e}") from e

    def set(self, func_id, key_hash, value, ttl=None):
        """Store a value in the cache with optional TTL in seconds.

        Args:
            func_id: Fully qualified cached function identifier.
            key_hash: Cache key hash for one invocation.
            value: Serialized value to store.
            ttl: Optional time-to-live in seconds.

        Returns:
            None. The cache entry is inserted or replaced.

        Raises:
            StorageError: If SQLite write operations fail.
        """
        try:
            conn = self._get_conn()
            expires_at = (
                0.0
                if ttl is not None and ttl <= 0
                else time.time() + ttl if ttl is not None else None
            )
            conn.execute(
                "INSERT OR REPLACE INTO cache_entries "
                "(func_id, key_hash, value, expires_at) VALUES (?,?,?,?)",
                (func_id, key_hash, value, expires_at),
            )
        except sqlite3.Error as e:
            raise StorageError(f"Failed to write cache: {e}") from e

    def delete_entry(self, func_id, key_hash):
        """Delete a specific cache entry by func_id and key_hash.

        Args:
            func_id: Fully qualified cached function identifier.
            key_hash: Cache key hash to delete.

        Returns:
            None. Matching cache entry is removed when present.

        Raises:
            StorageError: If SQLite delete operations fail.
        """
        try:
            conn = self._get_conn()
            conn.execute(
                "DELETE FROM cache_entries WHERE func_id=? AND key_hash=?",
                (func_id, key_hash),
            )
        except sqlite3.Error as e:
            raise StorageError(f"Failed to delete cache entry: {e}") from e

    def delete_func(self, func_id):
        """Delete all cache entries for a given function.

        Args:
            func_id: Fully qualified cached function identifier.

        Returns:
            None. Matching cache entries are removed.

        Raises:
            StorageError: If SQLite delete operations fail.
        """
        try:
            conn = self._get_conn()
            conn.execute(
                "DELETE FROM cache_entries WHERE func_id=?",
                (func_id,),
            )
        except sqlite3.Error as e:
            raise StorageError(f"Failed to delete function cache: {e}") from e

    def count(self, func_id):
        """Return the number of non-expired cache entries for a function.

        Args:
            func_id: Fully qualified cached function identifier.

        Returns:
            Number of live cache entries for the function.

        Raises:
            StorageError: If SQLite count operations fail.
        """
        try:
            conn = self._get_conn()
            cursor = conn.execute(
                "SELECT COUNT(*) FROM cache_entries "
                "WHERE func_id=? "
                "AND (expires_at IS NULL OR expires_at > ?)",
                (func_id, time.time()),
            )
            return cursor.fetchone()[0]
        except sqlite3.Error as e:
            raise StorageError(f"Failed to count cache entries: {e}") from e

    def purge_expired(self):
        """Remove all expired cache entries from the database."""
        try:
            conn = self._get_conn()
            conn.execute(
                "DELETE FROM cache_entries "
                "WHERE expires_at IS NOT NULL AND expires_at < ?",
                (time.time(),),
            )
        except sqlite3.Error as e:
            raise StorageError(f"Failed to purge expired cache: {e}") from e

    def list_funcs(self):
        """List distinct func_ids that currently hold cache entries.

        Returns:
            Sorted list of func_id strings present in cache_entries.

        Raises:
            StorageError: If SQLite read operations fail.
        """
        try:
            conn = self._get_conn()
            cursor = conn.execute(
                "SELECT DISTINCT func_id FROM cache_entries "
                "ORDER BY func_id"
            )
            return [row[0] for row in cursor.fetchall()]
        except sqlite3.Error as e:
            raise StorageError(f"Failed to list cached funcs: {e}") from e

    def reexpire(self, func_id, new_expires_at):
        """Rewrite expires_at on cache entries, returning rowcount.

        Used by the phytomni-cache maintenance CLI to batch-extend or
        clear per-entry expiry without re-running the underlying
        cached call. Operates on the live row set only — already-
        deleted entries are not resurrected.

        Args:
            func_id: Restrict the rewrite to one function id, or None
                to rewrite every cache_entries row.
            new_expires_at: Absolute Unix timestamp at which the
                entries should next expire, or None to make them
                permanent (no TTL).

        Returns:
            Number of rows updated.

        Raises:
            StorageError: If SQLite update operations fail.
        """
        try:
            conn = self._get_conn()
            if func_id is None:
                cursor = conn.execute(
                    "UPDATE cache_entries SET expires_at=?",
                    (new_expires_at,),
                )
            else:
                cursor = conn.execute(
                    "UPDATE cache_entries SET expires_at=? WHERE func_id=?",
                    (new_expires_at, func_id),
                )
            return cursor.rowcount
        except sqlite3.Error as e:
            raise StorageError(f"Failed to reexpire cache: {e}") from e

    # ────────── cache_meta ────────── #

    def get_meta(self, func_id):
        """Retrieve cache metadata for a function, or None if not found.

        Args:
            func_id: Fully qualified cached function identifier.

        Returns:
            Tuple of key parameters and compression flag, or None.

        Raises:
            StorageError: If SQLite metadata reads fail.
        """
        try:
            conn = self._get_conn()
            cursor = conn.execute(
                "SELECT key_params, compress FROM cache_meta WHERE func_id=?",
                (func_id,),
            )
            row = cursor.fetchone()
            if row is None:
                return None
            return json.loads(row[0]), bool(row[1])
        except sqlite3.Error as e:
            raise StorageError(f"Failed to read metadata: {e}") from e

    def set_meta(self, func_id, key_params, compress):
        """Store or update cache metadata for a function.

        Args:
            func_id: Fully qualified cached function identifier.
            key_params: Parameter names used in generated keys.
            compress: Whether values are stored with compression.

        Returns:
            None. Metadata is inserted or replaced.

        Raises:
            StorageError: If SQLite metadata writes fail.
        """
        try:
            conn = self._get_conn()
            conn.execute(
                "INSERT OR REPLACE INTO cache_meta "
                "(func_id, key_params, compress, created_at) "
                "VALUES (?,?,?,?)",
                (func_id, json.dumps(key_params), int(compress), time.time()),
            )
        except sqlite3.Error as e:
            raise StorageError(f"Failed to write metadata: {e}") from e

    # ────────── cache_locks ────────── #

    def try_acquire_lock(self, func_id, key_hash, owner, lock_expire):
        """Attempt to acquire a lock, returning True if successful.

        Args:
            func_id: Fully qualified cached function identifier.
            key_hash: Cache key hash to lock.
            owner: Lock owner identifier.
            lock_expire: Seconds after which stale locks are discarded.

        Returns:
            True when the caller owns the lock, otherwise False.

        Raises:
            StorageError: If SQLite lock operations fail.
        """
        conn = self._get_conn()
        now = time.time()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "DELETE FROM cache_locks "
                "WHERE func_id=? AND key_hash=? AND locked_at<?",
                (func_id, key_hash, now - lock_expire),
            )
            conn.execute(
                "INSERT OR IGNORE INTO cache_locks "
                "(func_id, key_hash, owner, locked_at) VALUES (?,?,?,?)",
                (func_id, key_hash, owner, now),
            )
            cursor = conn.execute(
                "SELECT owner FROM cache_locks WHERE func_id=? AND key_hash=?",
                (func_id, key_hash),
            )
            row = cursor.fetchone()
            conn.execute("COMMIT")
            return row is not None and row[0] == owner
        except sqlite3.Error as e:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                with contextlib.suppress(sqlite3.Error):
                    conn.close()
                self._local.conn = None
            raise StorageError(f"Failed to acquire lock: {e}") from e

    def release_lock(self, func_id, key_hash, owner):
        """Release a lock held by the given owner.

        Args:
            func_id: Fully qualified cached function identifier.
            key_hash: Cache key hash to unlock.
            owner: Lock owner identifier.

        Returns:
            None. The matching lock is deleted when present.

        Raises:
            StorageError: If SQLite lock release fails.
        """
        try:
            conn = self._get_conn()
            conn.execute(
                "DELETE FROM cache_locks WHERE func_id=? AND"
                " key_hash=? AND owner=?",
                (func_id, key_hash, owner),
            )
        except sqlite3.Error as e:
            raise StorageError(f"Failed to release lock: {e}") from e

    def cleanup_process_locks(self, pid):
        """Remove all locks held by processes matching the given PID.

        Args:
            pid: Process ID prefix used in lock owner strings.

        Returns:
            None. Matching process locks are removed.

        Raises:
            StorageError: If SQLite cleanup operations fail.
        """
        try:
            conn = self._get_conn()
            conn.execute(
                "DELETE FROM cache_locks WHERE owner LIKE ?",
                (f"{pid}:%",),
            )
        except sqlite3.Error as e:
            raise StorageError(f"Failed to cleanup process locks: {e}") from e

    def cleanup_func_locks(self, func_id):
        """Remove all locks for a given function.

        Args:
            func_id: Fully qualified cached function identifier.

        Returns:
            None. Matching function locks are removed.

        Raises:
            StorageError: If SQLite cleanup operations fail.
        """
        try:
            conn = self._get_conn()
            conn.execute(
                "DELETE FROM cache_locks WHERE func_id=?",
                (func_id,),
            )
        except sqlite3.Error as e:
            raise StorageError(f"Failed to cleanup function locks: {e}") from e

    def close(self):
        """Close the database connection and clean up process locks.

        Best-effort cleanup: the lock sweep and the connection close both
        log at WARNING and continue on failure so shutdown never raises.
        """
        try:
            self.cleanup_process_locks(os.getpid())
        except StorageError as exc:
            logger.warning("Failed to clean up process locks: %s", exc)
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error as exc:
                logger.warning("Failed to close cache connection: %s", exc)
            with self._connections_lock:
                self._connections.pop(id(conn), None)
            self._local.conn = None
