-- Runs once, when the postgres volume is created: Langfuse's own database, and the database
-- pytest uses on this machine (each test works in a scratch schema of its own inside it).
CREATE DATABASE langfuse;
CREATE DATABASE resolvelane_test;
