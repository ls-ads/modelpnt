// Run after cargo build --release --target wasm32-unknown-unknown.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

const built = new URL("./target/wasm32-unknown-unknown/release/modelpnt_terminal.wasm", import.meta.url);
const wasm = await WebAssembly.compile(await readFile(process.argv[2] ?? built));
assert.deepEqual(WebAssembly.Module.imports(wasm), []);
const { memory, reserve_input, render_frame, output_ptr } = new WebAssembly.Instance(wasm).exports;

function render(request) {
    const input = new TextEncoder().encode(JSON.stringify(request));
    const ptr = reserve_input(input.length);
    assert(ptr > 0);
    new Uint8Array(memory.buffer, ptr, input.length).set(input);
    const length = render_frame();
    const output = new Uint8Array(memory.buffer, output_ptr(), length);
    const response = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(output));
    assert(!response.error);
    if (response.quit) return "quit";
    assert.equal(response.effect, null);
    return response.runs.map(([, , text]) => text).join("\n");
}

const key = (key, mods = 0) => render({ key, mods });
const move = (sequence) => [...sequence].map((k) => key(k)).at(-1);

const init = {
    deployments: [{ name: "local", runtime: "llama" }, { name: "remote", runtime: "vllm" }],
    activity: [{ actor: "cli", kind: "smoke", deployment: "remote", outcome: "ok" }],
    benchmarks: [{ profile: "chat", output_tps: 42.5 }],
    experiments: [{ name: "latency", ranking: [{ variant: "bfloat16" }] }],
};
assert.match(render({ init }), /"name":"local"/);
move("/remote");
assert.match(key("Enter"), /"name":"remote"/);
assert.match(move("gt"), /smoke/);
assert.match(move("gt"), /42\.50/);
assert.match(move("gt"), /bfloat16/);
assert.match(move("1gt"), /local/);
assert.match(render({ update: { deployments: [{ name: "new" }] } }), /"name":"new"/);
assert.match(render({ init: { benchmarks: init.benchmarks } }), /42\.50/);
assert.match(key("?"), /Ctrl-l/);
key("Escape");
key("Tab");
key("j");
key("Tab", 1);
key("l", 2);
assert.equal(key("q"), "quit");
assert.match(render({ init: {}, cols: 40, rows: 12 }), /modelpnt/);
console.log("modelpnt browser terminal passed");
