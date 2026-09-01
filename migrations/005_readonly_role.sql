-- The SQL agent connects as this role. Statement validation in code rejects
-- non-SELECT queries, but it cannot stop "SELECT * FROM chunks" — that is a
-- perfectly valid read. This grant is the boundary that actually holds.
CREATE ROLE docintel_ro WITH LOGIN PASSWORD 'CHANGE_ME';
GRANT CONNECT ON DATABASE docintel TO docintel_ro;
GRANT USAGE ON SCHEMA public TO docintel_ro;
GRANT SELECT ON feature_gates TO docintel_ro;
-- Deliberately no grant on chunks, documents, tenants or usage_log.
