"""Wider fact categories and an optional text embedding on person facts."""
from alembic import op
import sqlalchemy as sa
import pgvector.sqlalchemy.vector

revision = "0004_fact_retrieval"
down_revision = "0003_voice_discovery"
branch_labels = None
depends_on = None

CHECK_NAME = "ck_person_facts_ck_person_facts_fact_category"
BASELINE_CATEGORIES = "'visual_descriptor', 'affiliation', 'hobby'"
ADDED_CATEGORIES = "'general', 'biographical', 'relationship', 'other'"


def upgrade():
    # Batch mode because SQLite cannot alter a CHECK constraint in place.
    with op.batch_alter_table("person_facts") as batch:
        batch.add_column(sa.Column(
            "embedding",
            pgvector.sqlalchemy.vector.VECTOR(dim=1024).with_variant(sa.JSON(), "sqlite"),
            nullable=True,
        ))
        batch.drop_constraint(op.f(CHECK_NAME), type_="check")
        batch.create_check_constraint(
            op.f(CHECK_NAME),
            f"fact_category IN ({BASELINE_CATEGORIES}, {ADDED_CATEGORIES})",
        )


def downgrade():
    # The baseline CHECK rejects the categories added above, so those facts
    # become uncategorized (NULL) rather than blocking the downgrade.
    op.execute(
        f"UPDATE person_facts SET fact_category = NULL WHERE fact_category IN ({ADDED_CATEGORIES})"
    )
    with op.batch_alter_table("person_facts") as batch:
        batch.drop_constraint(op.f(CHECK_NAME), type_="check")
        batch.create_check_constraint(
            op.f(CHECK_NAME),
            f"fact_category IN ({BASELINE_CATEGORIES})",
        )
        batch.drop_column("embedding")
