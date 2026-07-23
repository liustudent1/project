# Version-control policy for the Isaac 6.0.1 migration

## Tracked source of truth

Track project source, tests, planning schemas, canonical fixtures, configuration,
and concise human-readable verification records. The repository history is based
on the preserved original project HEAD and continues on
`migration/isaac601-m5p`.

Required binary geometry is tracked with Git LFS:

| Asset | Purpose | SHA-256 |
| --- | --- | --- |
| `source/arm_project/arm_project/robots/moxing2/PRO.usd` | Local gantry articulation | `ee901752f2b16e1a8f24eaa22b39eb404ad9422a2445a9e2a443ec984f65b06a` |
| `planning_data/parts/plane_fixture_001/plane_fixture.obj` | Canonical 40x40 fixture mesh | `315af7dd6f865af0c75b76dc1426967e9d715765b2d4aca4acb3322ad13edd84` |
| `planning_data/parts/plane_fixture_001_schema_small/part_mesh.obj` | 4x4 schema-test fixture mesh | `114a9f552b24ab5b20992e0068fb8f2a1097f752467b3e434f571daa829a0dec` |

The formal fixture manifests retain their own file and archive hashes. Updating a
fixture or contract requires a recorded regeneration and numerical comparison;
do not replace these assets casually.

## Local-only retained content

The following remain on disk but are intentionally ignored:

- `logs/` and Kit/runtime diagnostics;
- Python, pytest, Isaac, and editor caches;
- `planning_data/parts/_backups/` fixture snapshots;
- `planning_data/fixtures/legacy_archives/` pre-Gate-2.5 archives;
- checkpoints, exported models, and generated heavy geometry unless explicitly
  allow-listed in `.gitignore`.

Do not delete ignored evidence or backups as part of ordinary Git cleanup. Move
or remove them only under a separate, explicit retention decision.

## Commit and branch rules

- Keep `D:\arm_project` unchanged as the historical working copy.
- Work only in `D:\arm_project_isaac601_migration` on the migration branch.
- Never stage ignored logs, backups, caches, or unrelated large USD variants
  with `git add -f`.
- Keep contract/schema changes separate from generated-data changes and include
  their hashes in the commit message or documentation.
- Run targeted tests before committing and no-spray/TCP regressions before any
  spray-on or physical replay gate.
- No remote is configured for publication. Local commits must not be pushed
  until the user explicitly selects a destination and reviews the history.
