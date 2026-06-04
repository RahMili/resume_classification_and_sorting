---
id: LESSON-001
title: "Enforce file size limits for resume uploads"
domain: "API"
component: "API/resume-upload"
frequency: occasional
source_pr: "#?"
tags: []
req: REQ-5
created: 2026-06-04
---

## What Happened

The `/rank` endpoint currently validates the number of uploaded resumes and file extensions but does not enforce a per‑file size limit, leaving the service vulnerable to large payloads.

## Lesson

Add a size check (e.g., 5 MB) for each uploaded file and reject oversized files with a clear HTTP 400 error.

## Why It Matters

Without a size limit, a malicious client could upload extremely large files, exhausting memory or CPU, leading to denial‑of‑service conditions.

## Applies When

Any API endpoint accepts file uploads where size constraints are required to protect server resources.
