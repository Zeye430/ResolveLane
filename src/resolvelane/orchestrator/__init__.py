"""The case orchestrator: one state machine per contact reason, run in the commit transaction.

- ``machine``: reason modules as data (``reasons/*.yaml``) and the CI check of a machine.
- ``rules``: the named guards, effects and timer actions a module may use.
- ``engine``: applies events to workflows inside the store's unit of work.
- ``ports``: where P1 stops and the money path (P2) and the approval desk (P3) take over.
"""
