CREATE SCHEMA IF NOT EXISTS market;
CREATE TABLE IF NOT EXISTS market.spread_monthly (
    -- Bulk import tables intentionally omit a foreign key to ref.loads.
    load_id bigint NOT NULL,
    md5_key text NOT NULL, permno bigint, yyyymm integer NOT NULL, month_end date NOT NULL,
    spread double precision, edgems double precision, edges double precision,
    edge double precision, chl double precision, hj double precision,
    qm double precision, qw double precision
);
CREATE UNIQUE INDEX IF NOT EXISTS spread_monthly_load_key_month_idx
    ON market.spread_monthly (load_id, md5_key, yyyymm);
CREATE INDEX IF NOT EXISTS spread_monthly_load_permno_month_idx
    ON market.spread_monthly (load_id, permno, month_end);
DROP TRIGGER IF EXISTS frozen ON market.spread_monthly;
CREATE TRIGGER frozen BEFORE UPDATE OR DELETE ON market.spread_monthly
    FOR EACH ROW EXECUTE FUNCTION ref.reject_change();
ALTER TABLE market.spread_monthly ENABLE ALWAYS TRIGGER frozen;
DROP TRIGGER IF EXISTS no_truncate ON market.spread_monthly;
CREATE TRIGGER no_truncate BEFORE TRUNCATE ON market.spread_monthly
    FOR EACH STATEMENT EXECUTE FUNCTION ref.reject_change();
ALTER TABLE market.spread_monthly ENABLE ALWAYS TRIGGER no_truncate;
