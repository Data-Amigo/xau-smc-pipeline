"""initial schema

Revision ID: 0001
Revises: 
Create Date: 2026-12-03 17:30:47.495539
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = '0001'
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table('backtest_runs',
    sa.Column('run_id', sa.BigInteger().with_variant(sa.Integer(), 'sqlite'), autoincrement=True, nullable=False),
    sa.Column('variant', sa.String(length=8), nullable=False),
    sa.Column('is_baseline', sa.Boolean(), nullable=False),
    sa.Column('config_snapshot', sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), 'postgresql'), nullable=False),
    sa.Column('config_hash', sa.String(length=64), nullable=False),
    sa.Column('git_commit', sa.String(length=40), nullable=True),
    sa.Column('period_start', sa.DateTime(timezone=True), nullable=False),
    sa.Column('period_end', sa.DateTime(timezone=True), nullable=False),
    sa.Column('metrics', sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), 'postgresql'), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.PrimaryKeyConstraint('run_id')
    )
    op.create_table('bars',
    sa.Column('symbol', sa.String(length=32), nullable=False),
    sa.Column('timeframe', sa.String(length=4), nullable=False),
    sa.Column('time_utc', sa.DateTime(timezone=True), nullable=False),
    sa.Column('open', sa.Numeric(precision=14, scale=5), nullable=False),
    sa.Column('high', sa.Numeric(precision=14, scale=5), nullable=False),
    sa.Column('low', sa.Numeric(precision=14, scale=5), nullable=False),
    sa.Column('close', sa.Numeric(precision=14, scale=5), nullable=False),
    sa.Column('tick_volume', sa.BigInteger(), nullable=False),
    sa.Column('spread_points', sa.Integer(), nullable=False),
    sa.PrimaryKeyConstraint('symbol', 'timeframe', 'time_utc')
    )
    op.create_table('ingestion_log',
    sa.Column('id', sa.BigInteger().with_variant(sa.Integer(), 'sqlite'), autoincrement=True, nullable=False),
    sa.Column('symbol', sa.String(length=32), nullable=False),
    sa.Column('timeframe', sa.String(length=4), nullable=False),
    sa.Column('from_utc', sa.DateTime(timezone=True), nullable=True),
    sa.Column('to_utc', sa.DateTime(timezone=True), nullable=True),
    sa.Column('rows_received', sa.Integer(), nullable=False),
    sa.Column('rows_added', sa.Integer(), nullable=False),
    sa.Column('started_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('finished_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('status', sa.String(length=16), nullable=False),
    sa.Column('message', sa.Text(), nullable=True),
    sa.Column('quality', sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), 'postgresql'), nullable=True),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index('ix_ingestion_log_symbol_tf', 'ingestion_log', ['symbol', 'timeframe', 'started_at'], unique=False)
    op.create_table('equity',
    sa.Column('run_id', sa.BigInteger().with_variant(sa.Integer(), 'sqlite'), nullable=False),
    sa.Column('time_utc', sa.DateTime(timezone=True), nullable=False),
    sa.Column('balance', sa.Numeric(precision=14, scale=2), nullable=False),
    sa.Column('drawdown_pct', sa.Numeric(precision=7, scale=3), nullable=False),
    sa.ForeignKeyConstraint(['run_id'], ['backtest_runs.run_id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('run_id', 'time_utc')
    )
    op.create_table('signals',
    sa.Column('signal_id', sa.BigInteger().with_variant(sa.Integer(), 'sqlite'), autoincrement=True, nullable=False),
    sa.Column('run_id', sa.BigInteger().with_variant(sa.Integer(), 'sqlite'), nullable=True),
    sa.Column('source', sa.String(length=8), nullable=False),
    sa.Column('variant', sa.String(length=8), nullable=False),
    sa.Column('time_utc', sa.DateTime(timezone=True), nullable=False),
    sa.Column('direction', sa.String(length=5), nullable=False),
    sa.Column('swept_level', sa.Numeric(precision=14, scale=5), nullable=True),
    sa.Column('sweep_extreme', sa.Numeric(precision=14, scale=5), nullable=True),
    sa.Column('mss_level', sa.Numeric(precision=14, scale=5), nullable=True),
    sa.Column('fvg_low', sa.Numeric(precision=14, scale=5), nullable=True),
    sa.Column('fvg_high', sa.Numeric(precision=14, scale=5), nullable=True),
    sa.Column('entry', sa.Numeric(precision=14, scale=5), nullable=False),
    sa.Column('stop', sa.Numeric(precision=14, scale=5), nullable=False),
    sa.Column('target', sa.Numeric(precision=14, scale=5), nullable=False),
    sa.Column('features', sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), 'postgresql'), nullable=True),
    sa.Column('chart_path', sa.Text(), nullable=True),
    sa.ForeignKeyConstraint(['run_id'], ['backtest_runs.run_id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('signal_id')
    )
    op.create_index('ix_signals_run', 'signals', ['run_id'], unique=False)
    op.create_index('ix_signals_variant_time', 'signals', ['variant', 'time_utc'], unique=False)
    op.create_table('trades',
    sa.Column('trade_id', sa.BigInteger().with_variant(sa.Integer(), 'sqlite'), autoincrement=True, nullable=False),
    sa.Column('signal_id', sa.BigInteger().with_variant(sa.Integer(), 'sqlite'), nullable=False),
    sa.Column('entry_time', sa.DateTime(timezone=True), nullable=True),
    sa.Column('entry_price', sa.Numeric(precision=14, scale=5), nullable=True),
    sa.Column('exit_time', sa.DateTime(timezone=True), nullable=True),
    sa.Column('exit_price', sa.Numeric(precision=14, scale=5), nullable=True),
    sa.Column('exit_reason', sa.String(length=16), nullable=True),
    sa.Column('lots', sa.Numeric(precision=10, scale=2), nullable=True),
    sa.Column('risk_usd', sa.Numeric(precision=14, scale=2), nullable=True),
    sa.Column('pnl_usd', sa.Numeric(precision=14, scale=2), nullable=True),
    sa.Column('outcome_r', sa.Numeric(precision=8, scale=3), nullable=True),
    sa.Column('mae_r', sa.Numeric(precision=8, scale=3), nullable=True),
    sa.Column('mfe_r', sa.Numeric(precision=8, scale=3), nullable=True),
    sa.Column('sizing_note', sa.Text(), nullable=True),
    sa.ForeignKeyConstraint(['signal_id'], ['signals.signal_id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('trade_id')
    )
    op.create_index('ix_trades_signal', 'trades', ['signal_id'], unique=False)


def downgrade() -> None:
    op.drop_index('ix_trades_signal', table_name='trades')
    op.drop_table('trades')
    op.drop_index('ix_signals_variant_time', table_name='signals')
    op.drop_index('ix_signals_run', table_name='signals')
    op.drop_table('signals')
    op.drop_table('equity')
    op.drop_index('ix_ingestion_log_symbol_tf', table_name='ingestion_log')
    op.drop_table('ingestion_log')
    op.drop_table('bars')
    op.drop_table('backtest_runs')
