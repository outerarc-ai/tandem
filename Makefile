SHELL := /bin/bash
.PHONY: native build test selftest dual-check pack-check clean

H3_BUILD ?=
TANDEM ?= engine/target/release/tandem

native:
	source engine/scripts/env.sh && bash engine/scripts/build_csrc.sh

build: native
	cargo build --release --manifest-path engine/Cargo.toml

test: native
	cargo test --release --manifest-path engine/Cargo.toml

selftest: build
	$(TANDEM) gpu-selftest

dual-check: build
	@test -n "$(H3_BUILD)" || (echo "set H3_BUILD=/path/to/build" && exit 2)
	H3_BUILD=$(H3_BUILD) $(TANDEM) dual-check

pack-check:
	@test -n "$(FILE)" || (echo "usage: make pack-check FILE=dit_aligned.safetensors" && exit 2)
	python3 scripts/pack_aligned.py --check "$(FILE)" --align 256

clean:
	rm -rf engine/target engine/native engine/build build runs
