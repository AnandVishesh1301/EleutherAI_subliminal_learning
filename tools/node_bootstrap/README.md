# Node bootstrap (vishesh-owned A40 fleet nodes)

Rebuilds a fleet node (e.g. `a40-cluster-3`) from a wiped home. Everything runs from soar and is idempotent. Never target `goncalo-temp-1`; the scripts refuse it. Fleet rules are in `docs/CLUSTER_NODES.md`.

1. **SSH key (Phase 0).** Take the recovery password from `~/.config/a40-fleet/credentials.md` (mode 600, soar only) and run `ssh-copy-id -i ~/.ssh/id_ed25519.pub <alias>`.
   - Then append the node's `~/.ssh/id_ed25519.pub` to soar's `~/.ssh/authorized_keys`.
   - Add the `a40-cluster-*` blocks to the node's `~/.ssh/config`. soar is reached by its private IP.
2. **Shell, tools and clone (Phase A + B):**
   ```bash
   ssh <alias> 'bash -s -- --sha <pushed-sha>' < tools/node_bootstrap/bootstrap_node.sh
   ```
   - The exact `~/.zshrc`, `~/.zshenv`, `~/.local/bin/env` and `~/.bashrc` tail are the heredocs in `bootstrap_node.sh`, which is the one source for them.
   - `~/.zshrc` is soar's minimal config plus `POWERLEVEL9K_DISABLE_CONFIGURATION_WIZARD=true`; the p10k theme is never sourced.
   - `~/.zshenv` is soar's plus `SL_JOBQ_LOCK_PREFIX=/tmp/subliminal_jobq_vishesh` and `UV_FROZEN=1`.
   - No GitHub SSH on the node yet: pass `--no-clone` instead of `--sha` (shell files, uv, nvitop only), then re-run with `--sha` once `ssh -T git@github.com` works. `push_node_secrets.sh` then stops before `paths_local.yaml`, and step 4 waits for the clone.
3. **Secrets and agent config:** `tools/node_bootstrap/push_node_secrets.sh <alias>` (run on soar).
4. **Agent context:** `tools/node_bootstrap/sync_agent_context.sh <alias>` (run on soar).
   - Copies soar's untracked `.claude/` and untracked `docs/` one way to the node.
   - Re-run it whenever skills, rules or plans change on soar.
   - Tracked files (e.g. soar's uncommitted `CLAUDE.md` edits) are never copied; they arrive through commits.
5. **Verify:**
   - `claude mcp list` shows 5 connected.
   - `uv run python -c "import torch; print(torch.cuda.device_count())"` prints `8`.
   - `ssh <alias> 'ssh a40-cluster-1 hostname'` prints `soar-subliminal-0`.
