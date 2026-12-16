# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)

# Scoped quality gate ("区域门禁") + safe push wrapper.
#
# The three local previews share scripts/scoped_gate.sh. None replaces the
# full validation required for publication.

SHELL := /bin/sh

# Push must keep the SSH socket alive: the slow pre-push hook idles the
# connection. Use a keepalive instead of --no-verify so the hook still runs.
GIT_SSH_SOCK := /tmp/phytomni-git-github.sock
GIT_SSH_KEEPALIVE := ssh -o ServerAliveInterval=15 -o ServerAliveCountMax=120 -o TCPKeepAlive=yes -o ControlMaster=auto -o ControlPath=$(GIT_SSH_SOCK) -o ControlPersist=1800

.DEFAULT_GOAL := help
.PHONY: help commit-check hooks-check scoped precommit prepush full push
.PHONY: wheel-check release-prepare release-check ci-evidence

define GATE_HELP
Phytomni-Bot quality gate targets:

  make commit-check  validate unpublished commit messages
  make hooks-check   verify active project hooks without pushing
  make scoped      staged snapshot or, if empty, current edits
  make precommit   staged snapshot only
  make prepush     manual branch and working-tree preview only
  make full        run the full local gate without pushing
  make wheel-check   build and test fresh installs (preview)
  make ci-evidence   collect GitHub push checks for RELEASE_SHA into EVIDENCE_OUT
  make release-prepare build and verify one frozen candidate wheel
  make release-check evaluate release evidence offline without publishing
  make push        check active hooks; push with SSH keepalive
  make help        this message

The installed pre-push hook checks each outgoing commit tip.
endef

help:
	@$(info $(GATE_HELP)):

commit-check:
	@python3 scripts/validate_commit_messages.py --not-on-remotes HEAD

scoped:
	@scripts/scoped_gate.sh scoped

precommit:
	@scripts/scoped_gate.sh precommit

prepush:
	@scripts/scoped_gate.sh prepush

full:
	@scripts/validate_local.sh

wheel-check release-prepare:
	@python3 -B -m scripts.release_gate $@

release-check:
	@python3 -B -m scripts.release_check

ci-evidence:
	@python3 -B -m scripts.collect_ci_evidence

hooks-check push:
	@set -eu; \
	entry=$$(git --no-replace-objects cat-file blob HEAD:scripts/push_bootstrap.py); \
	test -n "$$entry"; \
	GIT_SSH_COMMAND='$(GIT_SSH_KEEPALIVE)' python3 -ISB -c "$$entry" $@ $(if $(filter push,$@),$(ARGS))
