-- The SQL agent connects as this role. Even a successful injection cannot write.
-- Statement validation in code is belt and braces; this is the real boundary.
CREATE ROLE docintel_ro WITH LOGIN PASSWORD '<generate one>';
GRANT CONNECT ON DATABASE docintel TO docintel_ro;
GRANT USAGE ON SCHEMA public TO docintel_ro;
GRANT SELECT ON feature_gates TO docintel_ro;
-- Deliberately no grant on chunks, documents, tenants or usage_log. The agent
-- should not be able to read them even if it generates a query that tries.
