#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
BIN="$ROOT/ngrc"
TMP=$(mktemp -d "${TMPDIR:-/tmp}/ngrc-smoke.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
cat > "$TMP/data.txt" <<'DATA'
User: hello
Assistant: hi there
User: how are you
Assistant: fine today
User: what is your name
Assistant: I am a compact model
DATA
"$BIN" train "$TMP/data.txt" --device cpu --bpe-size 300 --d 32 --layers 1 --heads 4 --d-ff 64 --seq-len 8 --batch 1 --steps 2 --save-every 1 --log-every 2 --val-split 0 --out "$TMP/model.bin" > "$TMP/train.log"
"$BIN" info "$TMP/model.bin" | grep -q 'format: GDN1'
"$BIN" info "$TMP/model.bin.ckpt" | grep -q 'format: GDN2.*optimizer=loaded'
"$BIN" train "$TMP/data.txt" --device cpu --d 32 --layers 1 --heads 4 --d-ff 64 --seq-len 8 --batch 1 --steps 3 --resume "$TMP/model.bin.ckpt" --log-every 1 --val-split 0 --out "$TMP/resumed.bin" > "$TMP/resume.log"
grep -q 'resuming .* after step 2' "$TMP/resume.log"
grep -q 'step 3 loss' "$TMP/resume.log"
"$BIN" info "$TMP/resumed.bin.ckpt" | grep -q 'step=3'
# A time limit must leave a resumable checkpoint behind.
"$BIN" train "$TMP/data.txt" --device cpu --bpe-size 300 --d 32 --layers 1 --heads 4 --d-ff 64 --seq-len 8 --batch 1 --steps 50 --max-hours 0.000000001 --val-split 0 --out "$TMP/limited.bin" > "$TMP/limit.log"
grep -q 'time limit reached at step 1 of 50' "$TMP/limit.log"
"$BIN" info "$TMP/limited.bin.ckpt" | grep -q 'optimizer=loaded step=1'
"$BIN" quantize "$TMP/model.bin" --q4 --out "$TMP/model.q4.bin" >/dev/null
"$BIN" info "$TMP/model.q4.bin" | grep -q 'format: GDQ1 Q4_0'
# Cyrillic text stored at the end of a corpus must still receive BPE merges.
awk 'BEGIN {
    for (i = 0; i < 6000; ++i) print "the quick brown fox jumps over the lazy dog near the river"
    for (i = 0; i < 1500; ++i) print "быстрая рыжая лиса перепрыгивает через ленивую собаку у реки"
}' > "$TMP/mixed.txt"
"$BIN" tokenize "$TMP/mixed.txt" --bpe-size 600 --bpe-bytes 65536 --out "$TMP/mixed.tok" > "$TMP/tokenize.log"
grep '^быстрая' "$TMP/mixed.txt" > "$TMP/russian.txt"
"$BIN" tokenize "$TMP/russian.txt" --tokenizer "$TMP/mixed.tok" --out "$TMP/russian.tok" > "$TMP/russian.log"
# Byte-level fallback gives about 1 byte per token; merged Cyrillic must give far more.
awk '/bytes\/tok/ { sub(/.*tokens \(/, ""); if ($1 + 0 < 3) exit 1; found = 1 } END { exit !found }' "$TMP/russian.log"

# Mixed corpus: documents and dialogues with tool calls, then a new phase with assistant-only loss.
awk 'BEGIN { for (i = 0; i < 300; ++i) printf "Plain article number %d about rivers and cities.\n<|end|>\n", i }' > "$TMP/docs.txt"
awk 'BEGIN { for (i = 0; i < 100; ++i) printf "User: найди файл %d\nAssistant: Ищу.\nCall: read_file\nnote.txt\nResult: 42\nAssistant: Там 42.\n<|end|>\n", i }' > "$TMP/dialog.txt"
"$BIN" build-corpus --source "$TMP/docs.txt:3:docs" --source "$TMP/dialog.txt:1:dialog" --tokens 20000 --bpe-size 400 --out "$TMP/mix.tok" > "$TMP/mix.log"
"$BIN" info "$TMP/mix.tok" | grep -q 'format: TOK1'
"$BIN" train "$TMP/mix.tok" --device cpu --d 32 --layers 1 --heads 4 --d-ff 64 --seq-len 16 --batch 2 --steps 2 --out "$TMP/pre.bin" > "$TMP/pre.log"
grep -q 'documents: [1-9]' "$TMP/pre.log"
"$BIN" build-corpus --source "$TMP/dialog.txt:1:dialog" --tokens 5000 --tokenizer "$TMP/pre.bin" --out "$TMP/sft.tok" >/dev/null
"$BIN" train "$TMP/sft.tok" --init "$TMP/pre.bin" --sft-mask --device cpu --seq-len 16 --batch 2 --steps 2 --out "$TMP/sft.bin" > "$TMP/sft.log"
grep -q 'loss on [1-9]' "$TMP/sft.log"
printf 'привет\n/quit\n' | "$BIN" chat "$TMP/sft.bin" --read-root "$TMP" --len 8 --system "Ты Gydra" > "$TMP/chat.log"
grep -q 'tools: read_file' "$TMP/chat.log"

printf '%s\n' 'GDN v3 smoke test passed'
