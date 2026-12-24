"""Create the prediction history table."""

from alembic import op
import sqlalchemy as sa


revision = "20261224_01"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("model", sa.String(length=100), nullable=False),
        sa.Column("p_sms", sa.Float(), nullable=False),
        sa.Column("p_control", sa.Float(), nullable=False),
        sa.Column("uplift", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sqlite_autoincrement=True,
    )
    op.create_index("ix_predictions_model_id", "predictions", ["model", "id"])


def downgrade() -> None:
    op.drop_index("ix_predictions_model_id", table_name="predictions")
    op.drop_table("predictions")
