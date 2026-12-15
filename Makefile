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
.PHONY: help commit-check scoped precommit prepush full push
.PHONY: wheel-check release-check

help:
	@printf 'Phytomni-Bot quality gate targets:\n\n'
	@printf '  make commit-check  validate unpublished commit messages\n'
	@printf '  make scoped      staged snapshot or, if empty, current edits\n'
	@printf '  make precommit   staged snapshot only\n'
	@printf '  make prepush     manual branch and working-tree preview only\n'
	@printf '  make full        run the full local gate without pushing\n'
	@printf '  make wheel-check   build and test fresh installs (preview)\n'
	@printf '  make release-check verify a frozen candidate; see release guide\n'
	@printf '  make push        check active hooks; push with SSH keepalive\n'
	@printf '  make help        this message\n\n'
	@printf 'The installed pre-push hook checks each outgoing commit tip.\n'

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

wheel-check release-check:
	@python3 -B -m scripts.release_gate $@

push:
	@set -eu; \
	entry=$$(git --no-replace-objects cat-file blob HEAD:scripts/push_bootstrap.py); \
	test -n "$$entry"; \
	GIT_SSH_COMMAND='$(GIT_SSH_KEEPALIVE)' python3 -ISB -c "$$entry" push $(ARGS)
