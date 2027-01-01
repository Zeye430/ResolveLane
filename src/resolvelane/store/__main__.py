"""python -m resolvelane.store migrate | status"""

import argparse
import logging
import sys

from resolvelane.logs import configure_logging
from resolvelane.settings import Settings
from resolvelane.store.db import Database
from resolvelane.store.migrate import SchemaMismatch, check_schema, migrate, supported_version

logger = logging.getLogger("resolvelane.store.migrate")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m resolvelane.store")
    parser.add_argument("command", choices=["migrate", "status"])
    args = parser.parse_args(argv)
    settings = Settings.from_env(service="migrate")
    configure_logging(settings)
    if settings.database_scratch:
        parser.error("RESOLVELANE_DATABASE_SCRATCH is set; scratch schemas are migrated when they are created")
    database = Database(settings.database_url, pool_min=0, pool_max=1,
                        connect_timeout_s=settings.database_connect_timeout_s)
    try:
        if args.command == "migrate":
            applied = migrate(database, lock_timeout_s=settings.migration_lock_timeout_s)
            logger.info("migrate_done applied=%s schema_version=%d", ",".join(map(str, applied)) or "-",
                        check_schema(database))
        else:
            try:
                version = check_schema(database)
            except SchemaMismatch as error:
                logger.error("schema_status %s", error)
                return 1
            logger.info("schema_status schema_version=%d supported=%d", version, supported_version())
    except Exception as error:
        logger.error("migrate_failed error=%s: %s", type(error).__name__, error)
        return 1
    finally:
        database.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
