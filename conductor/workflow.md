# Project Workflow - Tasa TAB AutoML Engine

## Guiding Principles

1. **The Plan is the Source of Truth:** All work must be tracked in `plan.md`.
2. **The Tech Stack is Deliberate:** Changes to the tech stack must be documented in `tech-stack.md` *before* implementation.
3. **Test-Driven Development (TDD):** Write unit tests before implementing functionality.
4. **Total Code Coverage:** **Mandatory 100% code coverage** for all new modules and features.
5. **Reproducibility First:** All models must use fixed seeds (`random_seed`) to ensure consistent results.
6. **Data Integrity:** Strict schema validation for all input data (CSVs and APIs) before processing.
7. **Security:** Zero-tolerance for hardcoded secrets. Use `.env` files for all sensitive configurations.
8. **Non-Interactive & CI-Aware:** Prefer non-interactive commands. Use `CI=true` for test runners.

## Task Workflow

### Standard Task Workflow (Per-Task)

1. **Select Task:** Choose the next available task from `plan.md`.
2. **Mark In Progress:** Change status to `[~]`.
3. **Write Failing Tests (Red):** Create tests that define the task's success. Ensure they fail.
4. **Implement (Green):** Write minimum code to pass tests.
5. **Verify Coverage:** Run `pytest --cov` or `npm test -- --coverage`. **Must be 100%.**
6. **Commit Changes:**
   - **Format:** `feat/fix/refactor(<scope>): <description>`
   - **Summary:** Include a detailed summary of "what" and "why" in the commit message body.
7. **Attach Git Notes:** Attach the same summary to the commit using `git notes add -m "<summary>" <commit_hash>`.
8. **Record SHA:** Update `plan.md` with the task completion `[x]` and the 7-char SHA.

### Phase Completion & Checkpointing

1. **Automated Verification:** Run the full test suite for the project.
2. **ML Validation:** Verify that model results (metrics/params) are being logged correctly.
3. **Manual Verification:** Propose and execute a manual plan (UIs or API calls) for the user to approve.
4. **Checkpoint Commit:** Create a commit `conductor(checkpoint): Checkpoint end of Phase X`.
5. **Audit Report:** Attach a full verification report (test results + user approval) via `git notes`.

## Development Commands

### Backend (Python/FastAPI)
- **Setup:** `pip install -r requirements.txt`
- **Run Server:** `uvicorn backend.main:app --reload`
- **Test:** `pytest`
- **Coverage:** `pytest --cov=backend`
- **Lint:** `ruff check .` or `flake8`

### Frontend (React/Vite)
- **Setup:** `npm install`
- **Run Dev:** `npm run dev`
- **Test:** `npm test`
- **Coverage:** `npm test -- --coverage`
- **Lint:** `npm run lint`

## ML Quality Gates
- [ ] Random seeds fixed in all model initializations.
- [ ] Input data passes Pydantic/Pandas schema validation.
- [ ] Model metrics (MAE, RMSE, MAPE) logged for every tournament run.
- [ ] Training execution time within defined performance thresholds.
- [ ] API endpoints fully documented in Swagger/OpenAPI.

## Commit Guidelines
- **feat**: New ML model, feature or UI component.
- **fix**: Bug in pipeline, model or interface.
- **docs**: Technical documentation or ML reports.
- **refactor**: Optimization of training loops or UI code.
- **test**: Adding missing coverage or edge case tests.

## Definition of Done
1. Code implementation complete.
2. **100% test coverage achieved.**
3. Passed all ML Quality Gates.
4. Changes committed per task with summaries in both message and Git Notes.
5. Phase checkpoint created and verified by the user.
