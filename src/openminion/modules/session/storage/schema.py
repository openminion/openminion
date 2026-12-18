from openminion.modules.storage.record_store import RecordStore


def _table_columns(record_store: RecordStore, table_name: str) -> set[str]:
    capabilities = record_store.capabilities()
    if bool(capabilities.get("raw_sql")):
        rows = record_store.query_dicts(f"PRAGMA table_info({table_name})")
        return {str(row["name"]) for row in rows}
    rows = record_store.query_dicts(
        """
        SELECT column_name AS name
        FROM information_schema.columns
        WHERE table_schema = current_schema()
          AND table_name = ?
        """,
        (table_name,),
    )
    return {str(row["name"]) for row in rows}


def _ensure_store_column(
    record_store: RecordStore,
    *,
    table_name: str,
    column_name: str,
    ddl_tail: str,
) -> None:
    columns = _table_columns(record_store, table_name)
    if not columns or column_name in columns:
        return
    record_store.execute_count(
        f"ALTER TABLE {table_name} ADD COLUMN {column_name} {ddl_tail}"
    )


def _recheck_column(
    record_store: RecordStore,
    *,
    table_name: str,
    column_name: str,
    ddl_tail: str,
) -> None:
    """Add a missing column, checking again inside the write transaction.

    Another store on the same file may add the column after the first check
    and before this one gets the write transaction.
    """
    if column_name in _table_columns(record_store, table_name):
        return
    with record_store.transaction():
        _ensure_store_column(
            record_store,
            table_name=table_name,
            column_name=column_name,
            ddl_tail=ddl_tail,
        )


def _migration_applied(record_store: RecordStore, version: int) -> bool:
    """Read one ledger entry; inside a write transaction it is current."""
    return bool(
        record_store.query_dicts(
            "SELECT 1 FROM migrations WHERE version = ?", (version,)
        )
    )


BOOTSTRAP_SCHEMA: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS sessions (
      session_id           TEXT PRIMARY KEY,
      created_at           TEXT NOT NULL,
      updated_at           TEXT NOT NULL,
      title                TEXT,
      status               TEXT NOT NULL,
      active_agent_id      TEXT,
      participants_json    TEXT NOT NULL DEFAULT '[]',
      root_goal            TEXT,
      tags_json            TEXT NOT NULL DEFAULT '[]',
      config_snapshot_ref  TEXT,
      meta_json            TEXT NOT NULL DEFAULT '{}'
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_sessions_status_updated
    ON sessions(status, updated_at)
    """,
    """
    CREATE TABLE IF NOT EXISTS turns (
      turn_id           TEXT PRIMARY KEY,
      session_id        TEXT NOT NULL,
      ts                TEXT NOT NULL,
      role              TEXT NOT NULL,
      content           TEXT NOT NULL,
      attachments_json  TEXT NOT NULL DEFAULT '[]',
      meta_json         TEXT NOT NULL DEFAULT '{}',
      FOREIGN KEY(session_id) REFERENCES sessions(session_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_turns_session_ts
    ON turns(session_id, ts, turn_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS events (
      event_id            TEXT PRIMARY KEY,
      session_id          TEXT NOT NULL,
      ts                  TEXT NOT NULL,
      type                TEXT NOT NULL,
      agent_id            TEXT,
      trace_id            TEXT,
      task_id             TEXT,
      parent_id           TEXT,
      payload_json        TEXT NOT NULL DEFAULT '{}',
      artifact_refs_json  TEXT NOT NULL DEFAULT '[]',
      memory_refs_json    TEXT NOT NULL DEFAULT '[]',
      status              TEXT,
      error_json          TEXT,
      FOREIGN KEY(session_id) REFERENCES sessions(session_id),
      FOREIGN KEY(parent_id) REFERENCES events(event_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_events_session_ts
    ON events(session_id, ts, event_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_events_trace
    ON events(trace_id, ts)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_events_type
    ON events(type, ts)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_events_status
    ON events(status, ts)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_events_agent
    ON events(agent_id, ts)
    """,
    """
    CREATE TABLE IF NOT EXISTS working_state (
      session_id        TEXT NOT NULL,
      version           INTEGER NOT NULL,
      ts                TEXT NOT NULL,
      state_ref         TEXT,
      state_inline_json TEXT,
      PRIMARY KEY(session_id, version),
      FOREIGN KEY(session_id) REFERENCES sessions(session_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_working_state_latest
    ON working_state(session_id, version DESC)
    """,
    """
    CREATE TABLE IF NOT EXISTS summaries (
      session_id         TEXT PRIMARY KEY,
      base_ref           TEXT,
      updated_at         TEXT NOT NULL,
      FOREIGN KEY(session_id) REFERENCES sessions(session_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS summary_deltas (
      session_id         TEXT NOT NULL,
      seq                INTEGER NOT NULL,
      delta_ref          TEXT NOT NULL,
      ts                 TEXT NOT NULL,
      PRIMARY KEY(session_id, seq),
      FOREIGN KEY(session_id) REFERENCES sessions(session_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_summary_deltas_session_ts
    ON summary_deltas(session_id, ts, seq)
    """,
)

EVENT_SOURCED_SCHEMA: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS session_events (
      event_id          TEXT PRIMARY KEY,
      session_id        TEXT NOT NULL,
      seq               INTEGER NOT NULL,
      timestamp         TEXT NOT NULL,
      event_type        TEXT NOT NULL,
      actor_type        TEXT NOT NULL,
      actor_id          TEXT,
      trace_id          TEXT,
      span_id           TEXT,
      task_id           TEXT,
      parent_event_id   TEXT,
      payload_json      TEXT NOT NULL DEFAULT '{}',
      refs_json         TEXT,
      importance        INTEGER NOT NULL DEFAULT 1,
      redaction         TEXT NOT NULL DEFAULT 'none',
      FOREIGN KEY(session_id) REFERENCES sessions(session_id),
      FOREIGN KEY(parent_event_id) REFERENCES session_events(event_id)
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS idx_session_events_session_seq
    ON session_events(session_id, seq)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_session_events_session_type_seq
    ON session_events(session_id, event_type, seq)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_session_events_trace
    ON session_events(trace_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_session_events_task
    ON session_events(task_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS session_snapshots (
      snapshot_id       TEXT PRIMARY KEY,
      session_id        TEXT NOT NULL,
      seq_upto          INTEGER NOT NULL,
      summary_short     TEXT NOT NULL,
      summary_long      TEXT,
      state_json        TEXT NOT NULL DEFAULT '{}',
      open_tasks_json   TEXT NOT NULL DEFAULT '[]',
      created_at        TEXT NOT NULL,
      FOREIGN KEY(session_id) REFERENCES sessions(session_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_session_snapshots_session_seq
    ON session_snapshots(session_id, seq_upto)
    """,
    """
    CREATE TABLE IF NOT EXISTS session_summaries (
      session_id        TEXT PRIMARY KEY,
      summary_short     TEXT NOT NULL,
      summary_long      TEXT,
      updated_at        TEXT NOT NULL,
      based_on_seq      INTEGER NOT NULL,
      FOREIGN KEY(session_id) REFERENCES sessions(session_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS session_turn_leases (
      session_id        TEXT PRIMARY KEY,
      owner             TEXT NOT NULL,
      request_id        TEXT NOT NULL,
      fence_token       INTEGER NOT NULL,
      acquired_at       TEXT NOT NULL,
      renewed_at        TEXT NOT NULL,
      expires_at        TEXT NOT NULL,
      released_at       TEXT,
      FOREIGN KEY(session_id) REFERENCES sessions(session_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_session_turn_leases_expires
    ON session_turn_leases(expires_at)
    """,
)

SESSION_CONTINUATION_SCHEMA: tuple[str, ...] = (
    """
    CREATE INDEX IF NOT EXISTS idx_session_events_parent_type
      ON session_events(parent_event_id, event_type)
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS idx_session_continuation_single_apply
      ON session_events(parent_event_id)
      WHERE event_type = 'session.continuation.applied'
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS idx_task_plan_single_step_start
      ON session_events(session_id, task_id)
      WHERE event_type = 'task_plan.step_started'
    """,
)

SESSION_SHARING_SCHEMA: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS session_shares (
      share_id TEXT PRIMARY KEY,
      session_id TEXT NOT NULL,
      token_hash TEXT NOT NULL UNIQUE,
      token_hint TEXT NOT NULL,
      created_by TEXT NOT NULL,
      created_at TEXT NOT NULL,
      expires_at TEXT NOT NULL,
      revoked_at TEXT,
      projection_policy_json TEXT NOT NULL DEFAULT '{}',
      meta_json TEXT NOT NULL DEFAULT '{}',
      schema_version TEXT NOT NULL DEFAULT 'session_share.v1',
      FOREIGN KEY(session_id) REFERENCES sessions(session_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_session_shares_session
    ON session_shares(session_id, created_at DESC)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_session_shares_expiry
    ON session_shares(expires_at)
    """,
)

SESSION_RETENTION_SCHEMA: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS session_retention_holds (
      hold_id TEXT PRIMARY KEY,
      session_id TEXT NOT NULL,
      reason TEXT NOT NULL,
      actor_id TEXT NOT NULL,
      created_at TEXT NOT NULL,
      released_at TEXT,
      schema_version TEXT NOT NULL DEFAULT 'session_retention_hold.v1',
      FOREIGN KEY(session_id) REFERENCES sessions(session_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_session_retention_holds_session
    ON session_retention_holds(session_id, released_at)
    """,
)

CRON_SCHEMA: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS cron_scheduler_control (
      singleton_id INTEGER PRIMARY KEY CHECK(singleton_id = 1),
      paused       INTEGER NOT NULL DEFAULT 0,
      reason       TEXT,
      actor        TEXT,
      updated_at   TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS cron_jobs (
      job_id             TEXT PRIMARY KEY,
      name               TEXT NOT NULL,
      description        TEXT,
      enabled            INTEGER NOT NULL DEFAULT 1,
      agent_id           TEXT,
      schedule_json      TEXT NOT NULL,
      payload_json       TEXT NOT NULL,
      delivery_json      TEXT NOT NULL DEFAULT '{"mode":"none"}',
      session_target     TEXT NOT NULL,
      wake_mode          TEXT NOT NULL DEFAULT 'now',
      delete_after_run   INTEGER NOT NULL DEFAULT 0,
      misfire_policy     TEXT NOT NULL DEFAULT 'run_once',
      max_lateness_s     INTEGER NOT NULL DEFAULT 600,
      max_concurrency    INTEGER NOT NULL DEFAULT 1,
      concurrency_key    TEXT,
      max_attempts       INTEGER NOT NULL DEFAULT 3,
      retry_backoff_s    INTEGER NOT NULL DEFAULT 30,
      next_due_at        TEXT,
      last_run_at        TEXT,
      created_at         TEXT NOT NULL,
      updated_at         TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_cron_jobs_enabled_due
    ON cron_jobs(enabled, next_due_at)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_cron_jobs_concurrency_key
    ON cron_jobs(concurrency_key)
    """,
    """
    CREATE TABLE IF NOT EXISTS cron_runs (
      run_id               TEXT PRIMARY KEY,
      job_id               TEXT,
      state                TEXT NOT NULL,
      due_at               TEXT NOT NULL,
      available_at         TEXT,
      started_at           TEXT,
      finished_at          TEXT,
      isolated_session_id  TEXT,
      summary              TEXT,
      artifact_refs_json   TEXT NOT NULL DEFAULT '[]',
      error_json           TEXT,
      output_json          TEXT NOT NULL DEFAULT '{}',
      lease_owner          TEXT,
      lease_expires_at     TEXT,
      delivery_targets_json TEXT NOT NULL DEFAULT '[]',
      attempts             INTEGER NOT NULL DEFAULT 0,
      created_at           TEXT NOT NULL,
      updated_at           TEXT NOT NULL,
      FOREIGN KEY(job_id) REFERENCES cron_jobs(job_id) ON DELETE SET NULL
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS idx_cron_runs_job_due
    ON cron_runs(job_id, due_at)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_cron_runs_job_created
    ON cron_runs(job_id, created_at DESC)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_cron_runs_state_lease
    ON cron_runs(state, lease_expires_at)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_cron_runs_state_available
    ON cron_runs(state, available_at, due_at)
    """,
    """
    CREATE TABLE IF NOT EXISTS cron_scope_state (
      concurrency_key     TEXT PRIMARY KEY,
      last_success_run_id TEXT NOT NULL,
      last_success_at     TEXT NOT NULL,
      watermark_json      TEXT NOT NULL DEFAULT '{}',
      updated_at          TEXT NOT NULL
    )
    """,
)

V15_SCHEMA: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS prompt_contexts (
      prompt_context_id    TEXT PRIMARY KEY,
      session_id           TEXT NOT NULL,
      created_at           TEXT NOT NULL,
      closed_at            TEXT,
      status               TEXT NOT NULL DEFAULT 'active',
      seed_bundle_id       TEXT,
      checkpoint_id        TEXT,
      prefix_hash          TEXT,
      rollover_reason      TEXT,
      meta_json            TEXT NOT NULL DEFAULT '{}',
      FOREIGN KEY(session_id) REFERENCES sessions(session_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_prompt_contexts_session_status
    ON prompt_contexts(session_id, status, created_at DESC)
    """,
    """
    CREATE TABLE IF NOT EXISTS compression_checkpoints (
      checkpoint_id        TEXT PRIMARY KEY,
      session_id           TEXT NOT NULL,
      bundle_json          TEXT NOT NULL,
      up_to_event_id       TEXT,
      created_at           TEXT NOT NULL,
      reason               TEXT,
      meta_json            TEXT NOT NULL DEFAULT '{}',
      FOREIGN KEY(session_id) REFERENCES sessions(session_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_compression_checkpoints_session
    ON compression_checkpoints(session_id, created_at DESC)
    """,
    """
    CREATE TABLE IF NOT EXISTS seed_bundles (
      seed_id              TEXT PRIMARY KEY,
      session_id           TEXT NOT NULL,
      source_bundle_id     TEXT NOT NULL,
      source_checkpoint_id TEXT,
      sections_json        TEXT NOT NULL DEFAULT '[]',
      total_tokens         INTEGER NOT NULL DEFAULT 0,
      budgets_json         TEXT NOT NULL DEFAULT '{}',
      up_to_event_id       TEXT,
      created_at           TEXT NOT NULL,
      meta_json            TEXT NOT NULL DEFAULT '{}',
      FOREIGN KEY(session_id) REFERENCES sessions(session_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_seed_bundles_session
    ON seed_bundles(session_id, created_at DESC)
    """,
    """
    CREATE TABLE IF NOT EXISTS run_records (
      run_id               TEXT PRIMARY KEY,
      session_id           TEXT NOT NULL,
      invocation_id        TEXT,
      thread_id            TEXT,
      prompt_context_id    TEXT,
      run_type             TEXT NOT NULL DEFAULT 'llm',
      status               TEXT NOT NULL DEFAULT 'pending',
      started_at           TEXT,
      finished_at          TEXT,
      input_tokens         INTEGER,
      output_tokens        INTEGER,
      model_id             TEXT,
      meta_json            TEXT NOT NULL DEFAULT '{}',
      FOREIGN KEY(session_id) REFERENCES sessions(session_id),
      FOREIGN KEY(prompt_context_id) REFERENCES prompt_contexts(prompt_context_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_run_records_session_status
    ON run_records(session_id, status, started_at DESC)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_run_records_session_thread
    ON run_records(session_id, thread_id, started_at DESC)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_run_records_invocation
    ON run_records(invocation_id, started_at DESC)
    """,
    """
    CREATE TABLE IF NOT EXISTS message_refs (
      ref_id               TEXT PRIMARY KEY,
      session_id           TEXT NOT NULL,
      run_id               TEXT,
      event_id             TEXT,
      role                 TEXT NOT NULL,
      content_ref          TEXT,
      content_inline       TEXT,
      seq                  INTEGER NOT NULL DEFAULT 0,
      created_at           TEXT NOT NULL,
      meta_json            TEXT NOT NULL DEFAULT '{}',
      FOREIGN KEY(session_id) REFERENCES sessions(session_id),
      FOREIGN KEY(run_id) REFERENCES run_records(run_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_message_refs_session_seq
    ON message_refs(session_id, seq)
    """,
)
