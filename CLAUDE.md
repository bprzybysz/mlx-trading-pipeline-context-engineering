## Core Principles

### Syntropy MCP First
- Use `mcp__syntropy__<server>_<tool>` format
- Prefer Syntropy tools over bash/cmdline

### No Fishy Fallbacks
- Fast failure: Let exceptions bubble up
- Actionable errors: Include 🔧 troubleshooting
- No silent corruption

### KISS
- Simple solutions first
- Clear code over clever code
- Minimal dependencies (stdlib only)
- Single responsibility per function

### UV Package Management - STRICT
```bash
uv add package-name              # Production
uv add --dev package-name        # Development
uv sync                          # Install

# ❌ FORBIDDEN: Manual pyproject.toml editing
```

### Ad-Hoc Code Policy
- Max 3 LOC inline
- Longer code → tmp/ file and execute
- Must execute via run_py

## Quick Commands

```bash
cd tools

# Validation & health
uv run ce validate --level all
uv run ce context health
uv run ce git status

# Cleanup
uv run ce vacuum                  # Dry-run (report only)
uv run ce vacuum --execute        # Delete temp files only
uv run ce vacuum --auto           # Delete temp files + obsolete docs/dead links

# Testing
uv run pytest tests/ -v

# Run Python (3 LOC max ad-hoc)
uv run ce run_py "print('hello')"
uv run ce run_py ../tmp/script.py
```

## Framework Initialization

**Quick Start** (Automated - RECOMMENDED):
```bash
npx syntropy-mcp init ce-framework
```
Time: <5 minutes | Automatically extracts 50 files, reorganizes tools, blends settings

**Manual Setup**: See [examples/INITIALIZATION.md](examples/INITIALIZATION.md) for complete CE 1.1 initialization guide.

**Manual Key Steps** (5-phase workflow):
1. **Bucket Collection**: Extract existing Serena memories, examples, PRPs, CLAUDE.md, .claude directory
2. **User Files Migration**: Copy validated user files with `type: user` YAML headers
3. **Repomix Package Handling**: Extract ce-infrastructure.xml to /system/ subfolders
4. **Blending**: Merge framework + user files (CLAUDE.md sections, settings.local.json, commands)
5. **Cleanup**: Remove initialization artifacts, verify structure

**Repomix Usage** (manual context loading):

```bash
# Load workflow docs (commands, validation, PRP patterns)
# Reference package - stored in .ce/, not extracted during initialization
cat .ce/ce-workflow-docs.xml

# Load infrastructure docs (memories, rules, system architecture)
# Extracted to /system/ subfolders during Phase 3 of initialization
npx repomix --unpack .ce/ce-infrastructure.xml --target tmp/extraction/
```

**Repomix Package Structure** (CE 1.1):
- **ce-workflow-docs.xml**: 85KB (reference package, not extracted)
- **ce-infrastructure.xml**: 206KB (all framework files with /system/ organization)
- **Combined**: 291KB total

**Build and Distribution**:
```bash
# Regenerate packages and distribute to syntropy-mcp
.ce/build-and-distribute.sh
```
This script regenerates both packages and copies them to `syntropy-mcp/boilerplate/ce-framework/` for automated init.

**Migration Scenarios**:

All scenarios documented in [INITIALIZATION.md](examples/INITIALIZATION.md) with scenario-specific variations within each phase:
- **Greenfield**: New project setup (10 min)
- **Mature Project**: Add CE to existing codebase (45 min)
- **CE 1.0 Upgrade**: Upgrade CE 1.0 → CE 1.1 (40 min)
- **Partial Install**: Complete partial CE installation (15 min)

**Memory Type System** (CE 1.1):

Framework memories (23 files) use `type: regular` by default:
```yaml
---
type: regular
category: documentation
tags: [tag1, tag2, tag3]
created: "2025-11-04T17:30:00Z"
updated: "2025-11-04T17:30:00Z"
---
```

**Critical Memory Candidates** (upgrade during initialization):
- code-style-conventions.md
- suggested-commands.md
- task-completion-checklist.md
- testing-standards.md
- tool-usage-syntropy.md
- use-syntropy-tools-not-bash.md

**User File Headers** (added during Phase 2 of initialization):

User memories:
```yaml
---
type: user
source: target-project
created: "2025-11-04T00:00:00Z"
updated: "2025-11-04T00:00:00Z"
---
```

User PRPs:
```yaml
---
prp_id: USER-001
title: User Feature Implementation
status: completed
created: "2025-11-04"
source: target-project
type: user
---
```

**See Also**:
- [examples/INITIALIZATION.md](examples/INITIALIZATION.md) - Complete initialization guide
- [.serena/memories/README.md](.serena/memories/README.md) - Memory type system documentation
- [examples/templates/PRP-0-CONTEXT-ENGINEERING.md](examples/templates/PRP-0-CONTEXT-ENGINEERING.md) - Document framework installation

## Tool Naming Convention

Format: `mcp__syntropy__<server>_<tool>`
- `mcp__` - MCP prefix (double underscore)
- `syntropy__` - Syntropy server (double underscore)
- `<server>_` - Server name + single underscore
- `<tool>` - Tool name

Example: `mcp__syntropy__serena_find_symbol`

## Allowed Tools Summary

**Post-Lockdown State** (after PRP-A & PRP-D):
- **Before**: 87 MCP tools (via Syntropy aggregator)
- **After**: 28 MCP tools (59 denied for native tool preference)
- **Token reduction**: ~44k tokens (96% reduction from 46k→2k)

### Kept Tools by Category

**Serena** (13 tools): Code symbol navigation
- activate_project, find_symbol, get_symbols_overview, search_for_pattern
- find_referencing_symbols, replace_symbol_body, write_memory, read_memory
- list_memories, create_text_file, read_file, list_dir, delete_memory

**Linear** (9 tools): Project management integration
- create_issue, get_issue, list_issues, update_issue
- list_projects, list_teams, list_users, get_team, create_project

**Context7** (2 tools): Library documentation
- resolve_library_id, get_library_docs

**Thinking** (1 tool): Complex reasoning
- sequentialthinking

**Syntropy System** (3 tools): System utilities
- healthcheck (MCP diagnostics)
- enable_tools (dynamic tool management)
- list_all_tools (list all available tools with states)

**Bash Commands** (~50 patterns): See "Command Permissions" section below
**Native Tools**: Read, Write, Edit, Glob, Grep, WebSearch, WebFetch

### Denied Tools (55 total)

**Rationale**: Native Claude Code tools provide equivalent or better functionality

**Categories**:
- Filesystem (8): Use Read, Write, Edit, Glob instead
- Git (5): Use Bash(git:*) instead
- GitHub (26): Use Bash(gh:*) instead
- Repomix (4): Use incremental Glob/Grep/Read instead
- Playwright (6): Use WebFetch or Bash(playwright CLI) instead
- Perplexity (1): Use WebSearch instead
- Syntropy (5): Use Read for docs, rare-use tools

**Full details**: See [TOOL-USAGE-GUIDE.md](TOOL-USAGE-GUIDE.md)

## Command Permissions

**Permission Model**: Auto-allow safe commands, ask-first for potentially destructive operations.

### Auto-Allow Patterns (~35 bash patterns)

Commands that never prompt:

**File Inspection**:
- `ls`, `cat`, `head`, `tail`, `less`, `more`, `file`, `stat`

**Navigation**:
- `cd`, `pwd`, `which`, `whereis`

**Search**:
- `find`, `grep`, `rg`, `tree`

**Text Processing**:
- `sed`, `awk`, `sort`, `uniq`, `cut`, `diff`, `comm`, `wc`

**Environment**:
- `env`, `ps`, `echo`

**Development**:
- `git` (all operations), `gh` (GitHub CLI)
- `uv`, `uvx`, `pytest`
- `python`, `python3`

**Special Cases**:
- `rm -rf ~/.mcp-auth` (MCP troubleshooting)

**Full list**: See `.claude/settings.local.json` "allow" array

### Ask-First Patterns (15 patterns)

Commands that require confirmation:

**File Operations** (potentially destructive):
- `rm`, `mv`, `cp`

**Network Operations**:
- `curl`, `wget`, `nc`, `telnet`, `ssh`, `scp`, `rsync`

**Package Management**:
- `brew install`, `npm install`, `pip install`, `gem install`

**System Operations**:
- `sudo` (any sudo command)

**Rationale**: Safety gate for operations that modify files, access network, or require elevated privileges.

**Full list**: See `.claude/settings.local.json` "ask" array

### Permission Behavior

**Unlisted commands**: Prompt by default (ask before execution)
**Workaround**: Add to allow list in `.claude/settings.local.json` if frequently used

## Testing Standards

**TDD**: Test first → fail → implement → refactor

**Real functionality**: No fake results, no mocks in tests

**Test before critical changes** (tool naming, API changes, refactoring)

## Code Quality

- Functions: 50 lines (single responsibility)
- Files: 300-500 lines (logical modules)
- Classes: 100 lines (single concept)
- Mark mocks with FIXME in production code

## Context Commands

```bash
# Sync all PRPs with codebase
cd tools && uv run ce update-context

# Sync specific PRP
cd tools && uv run ce update-context --prp PRPs/executed/PRP-6.md

# Fast drift check (2-3s vs 10-15s)
cd tools && uv run ce analyze-context

# Force re-analysis
cd tools && uv run ce analyze-context --force
```

**Drift Exit Codes**:
- 0: <5% (healthy)
- 1: 5-15% (warning)
- 2: ≥15% (critical)

## Batch PRP Generation

**Decompose large plans into staged, parallelizable PRPs with automatic dependency analysis**

```bash
# Create plan document
vim FEATURE-PLAN.md

# Generate all PRPs with parallel subagents
/batch-gen-prp FEATURE-PLAN.md

# Output: Multiple PRPs with format PRP-X.Y.Z
#   X = Batch ID (next free number)
#   Y = Stage number
#   Z = Order within stage
```

**Plan Format**:
```markdown
# Plan Title

## PRP Sizing

```bash
cd tools && uv run ce prp analyze <path-to-prp.md>
```

**Size Categories**:
- GREEN: ≤700 lines, ≤8h, LOW-MEDIUM risk
- YELLOW: 700-1000 lines, 8-12h, MEDIUM risk
- RED: >1000 lines, >12h, HIGH risk

**Exit Codes**: 0 (GREEN), 1 (YELLOW), 2 (RED)

## Testing Patterns

**Strategy pattern** for composable testing:
- **Unit**: Test single strategy in isolation
- **Integration**: Test subgraph with real + mock
- **E2E**: Full pipeline, all external deps mocked

**Mock Strategies**: MockSerenaStrategy, MockContext7Strategy, MockLLMStrategy

**Real Strategies**: RealParserStrategy, RealCommandStrategy

## Documentation Standards

**Mermaid Diagrams**: Always specify text color
- Light backgrounds → `color:#000`
- Dark backgrounds → `color:#fff`
- Format: `style X fill:#bgcolor,color:#textcolor`

## Efficient Doc Review

**Grep-first validation** (90% token reduction):
1. Structural validation (Grep patterns, 1-2k tokens)
2. Code quality checks (Grep anti-patterns, 500 tokens)
3. Targeted reads (2-3 files only, 3-5k tokens)

**Total**: ~5-7k tokens vs 200k+ for read-all

## Resources

- `.ce/` - System boilerplate (don't modify)
- `.ce/RULES.md` - Framework rules
- `PRPs/[executed,feature-requests]` - Feature requests
- `examples/` - Framework patterns and user code

## Troubleshooting

### Common Issues
- **MLX not found**: Reinstall with `pip install mlx>=0.19.0`
- **GPU acceleration disabled**: Check Metal availability with MLX
- **Memory issues**: Reduce concurrent tasks via `MAX_CONCURRENT_TASKS=4`
- **LightGBM GPU issues**: Install via conda-forge for Apple Silicon

### Framework Issues

```bash
# Tool not found
cd tools && uv pip install -e .

# Tests failing
uv sync
uv run pytest tests/ -v

# Linear "Not connected"
rm -rf ~/.mcp-auth

# Check PRP's Linear issue ID
grep "^issue:" PRPs/executed/PRP-12-feature.md
```

### Issue: "Permission prompt for safe command"

**Symptom**: Commands like `ls` or `cat` prompt for permission

**Cause**: Command not in auto-allow list

**Solution**:
1. Check if command matches pattern: `grep 'Bash(ls' .claude/settings.local.json`
2. If missing, add pattern to allow list
3. Or approve once (permission remembered for session)

### Issue: "Command denied" or "tool not found"

**Symptom**: MCP tool like `mcp__syntropy__filesystem_read_file` fails

**Cause**: Tool in deny list (post-lockdown)

**Solution**:
1. Check TOOL-USAGE-GUIDE.md for alternative
2. Example: `filesystem_read_file` → Use `Read` (native) instead
3. If tool should be allowed, remove from deny list (rare)

### Issue: "MCP tools context too large"

**Symptom**: Token usage warning for MCP tools

**Cause**: Deny list not applied (MCP not reconnected)

**Solution**:
```bash
# Reconnect MCP servers
/mcp

# Verify token reduction
# Expected: ~2k tokens for MCP tools (was ~46k)
```

### Monitoring
- Application logs: `trading_pipeline.log`
- Pipeline metrics via `/metrics` endpoint
- Component health checks in main event loop
- Apple Silicon specific metrics (P-core/E-core utilization, GPU usage)

## Architecture Overview

This is an Apple Silicon-optimized real-time trading pipeline with MLX GPU acceleration. The system processes 10k+ samples/second with sub-10ms inference latency.

### Core Architecture Pattern
The pipeline follows an async task-based architecture centered around the `MLXTaskExecutor`:

```
Data Ingestion → Feature Engine → Model Training/Inference → API Service
       ↓              ↓               ↓                    ↓
   MQTT/WS       37+ Technical    GPU-Accelerated      FastAPI
   Streams       Indicators       LightGBM/MLX         Endpoints
```

### Key Components

1. **MLX Task Executor** (`trading_pipeline_executor.py`): Central async task coordinator with Apple Silicon GPU scheduling
2. **Feature Engine** (`trading_pipeline_features.py`): Stateful computation of 37+ technical indicators
3. **Data Ingestion** (`trading_pipeline_ingestion_hot.py`): Real-time MQTT/WebSocket stream processing
4. **Model Training** (`trading_pipeline_training.py`): GPU-accelerated LightGBM with Optuna optimization
5. **Inference Service** (`trading_pipeline_inference.py`): Sub-10ms prediction API with FastAPI
6. **Historical Data Fetcher** (`src/mlx_trading_pipeline/historical_data_fetcher.py`): Async historical data retrieval
7. **Sentiment Service** (`src/mlx_trading_pipeline/sentiment_service.py`): News sentiment analysis integration

### Entry Points
- **Main Pipeline**: `main.py` - Full trading system orchestration
- **Integrated Pipeline**: `src/mlx_trading_pipeline/main_integrated.py` - Alternative entry point
- **Complete Pipeline Test**: `test_complete_pipeline.py` - End-to-end validation

### Data Models
All data structures use Pydantic models in `trading_pipeline_models.py` for type safety:
- `MarketData`: OHLCV market data
- `FeatureVector`: ML model input with 37+ features
- Additional models for API requests/responses

### Technology Stack Specifics

**Apple Silicon Optimization:**
- MLX framework for GPU/ANE acceleration
- Metal backend for LightGBM
- Unified memory architecture utilization
- Performance: 12,500 samples/sec vs 3,200 traditional

**Async Architecture:**
- Priority-based task execution
- Resource-aware scheduling
- Circuit breaker pattern with `purgatory` library
- MQTT client connection management

**ML Pipeline:**
- Stateful feature computation with 200-sample history
- GPU-accelerated training with early stopping
- Real-time inference with model versioning
- Optuna hyperparameter optimization

## Configuration Management

### Environment Variables
Set in development:
```bash
export TRADING_SYMBOLS="AAPL,TSLA,NVDA,MSFT,GOOGL"
export ENABLE_GPU=true
export API_PORT=8000
```

### Time Horizon Configs
Configuration files in `configs/time_horizons/`:
- `horizon_1min.json` - 1-minute trading intervals
- `horizon_10min.json` - 10-minute trading intervals

### Mock Data
Test data available in `workbench/sample_data/`:
- `mock_market_data.parquet` - Historical market data
- `mock_news_data.json` - Sample news/sentiment data
- `mock_api_server.py` - Testing API server

## Development Commands

### Environment Setup
```bash
# Install dependencies
make install

# Setup development environment  
make setup

# Rebuild environment from scratch
make rebuild
```

### Core Pipeline Operations
```bash
# Run main trading pipeline
make run
python main.py

# Run with mock data for testing
make run-mock-api

# Fetch historical data (User Story 1)
make fetch-historical-data

# Train unified models (User Story 3)  
make train-models
```

### Testing
```bash
# Run all tests
make test
pytest tests/ -v --tb=short

# Run integration tests only
make test-integration

# Run performance benchmarks
make test-performance

# Quick test subset
make quick-test
```

### Code Quality
```bash
# Lint code (run before commits)
make lint
uv run ruff check . --fix

# Format code
make format
uv run black . --line-length 88

# Type checking
make type-check
uv run mypy . --ignore-missing-imports
```

### Pipeline Validation
```bash
# Validate complete pipeline setup
make validate-pipeline

# Check pipeline component status
make status
```

## Development Workflow

### Package Manager
This project uses `uv` as the package manager for ultra-fast dependency resolution. Always use `uv run` or `make` commands rather than direct `python` commands.

### Testing Strategy
- Unit tests for individual components
- Integration tests for full pipeline
- Performance benchmarks with specific Apple Silicon metrics
- Mock data testing with realistic market scenarios

### Apple Silicon Considerations
- Code optimized for M1/M2/M3 processors
- GPU acceleration through MLX and Metal backend
- Unified memory architecture awareness
- Thermal throttling monitoring

### Circuit Breaker Migration
The project has migrated from `pybreaker` to `purgatory` for circuit breaker functionality. See `src/mlx_trading_pipeline/circuit_breaker_migration.py` for implementation details.