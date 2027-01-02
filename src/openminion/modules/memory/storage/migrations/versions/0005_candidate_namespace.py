"""Persist candidate namespaces without inferring authority for existing rows."""

from sqlalchemy import inspect

from openminion.modules.memory.errors import MigrationRequiredError

revision = "0005_candidate_namespace"
down_revision = "0004_namespace"
branch_labels = None
depends_on = None


def upgrade() -> None:
    from alembic import op

    bind = op.get_bind()
    columns = {
        column["name"] for column in inspect(bind).get_columns("memory_candidates")
    }
    if "namespace_json" not in columns:
        bind.exec_driver_sql(
            "ALTER TABLE memory_candidates ADD COLUMN namespace_json TEXT"
        )


def downgrade() -> None:
    from alembic import op

    present = (
        op.get_bind()
        .exec_driver_sql(
            "SELECT 1 FROM memory_candidates WHERE namespace_json IS NOT NULL LIMIT 1"
        )
        .first()
    )
    if present is not None:
        raise MigrationRequiredError(
            "Cannot discard candidate namespaces; restore the pre-upgrade backup "
            "to return to an older schema."
        )
    op.drop_column("memory_candidates", "namespace_json")
