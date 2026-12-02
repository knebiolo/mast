---
description: Review my uncommitted changes for mistakes
---
Review the uncommitted changes below. Do not edit any file.

Changed files:
!`git status --short`

Changes:
!`git diff`

List problems from most to least serious. For each one give the file and line, what is wrong, and a
concrete example of when it would give a wrong result. Look for: changed behavior or output columns,
missing or weak tests, errors that are hidden instead of raised, float32 used for epoch seconds, real
study names or tag IDs in code or tests, and documentation that no longer matches the code.
If you find nothing serious, say so and list what you checked.
