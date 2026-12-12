//! Build-time synthetic TR+EN technical vocabulary and code-switching N-gram generator.
//!
//! Embeds 500+ real English technical terms & acronyms (extensible via `--tech-terms` to 3,000+),
//! generates Turkish apostrophe-inflected forms using English-to-Turkish pronunciation vowel
//! harmony and consonant assimilation rules, and emits realistic TR+EN auxiliary-verb phrases
//! into the `Domain::Tech` bucket.

use std::collections::HashSet;

use core_types::tr_to_lowercase;
use model_format::{HAS_APOSTROPHE, IS_TECH_SYNTHETIC};

use crate::clean::is_valid_clean_token;

/// Vowel harmony class for Turkish suffix attachment based on English pronunciation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VowelHarmony {
    /// Last spoken vowel is `a` or `ı` -> 4-way `ı`, 2-way `a` (e.g. `docker`, `pr`, `json`, `rust`).
    BackUnrounded,
    /// Last spoken vowel is `o` or `u` -> 4-way `u`, 2-way `a` (e.g. `repo`, `node`, `pod`, `gpu`, `linux`).
    BackRounded,
    /// Last spoken vowel is `e` or `i` -> 4-way `i`, 2-way `e` (e.g. `api`, `sql`, `branch`, `commit`, `cache`).
    FrontUnrounded,
    /// Last spoken vowel is `ö` or `ü` -> 4-way `ü`, 2-way `e` (e.g. `queue`, `menu`, `value`, `module`).
    FrontRounded,
}

impl VowelHarmony {
    #[inline]
    const fn four_way(self) -> &'static str {
        match self {
            VowelHarmony::BackUnrounded => "ı",
            VowelHarmony::BackRounded => "u",
            VowelHarmony::FrontUnrounded => "i",
            VowelHarmony::FrontRounded => "ü",
        }
    }

    #[inline]
    const fn two_way(self) -> &'static str {
        match self {
            VowelHarmony::BackUnrounded | VowelHarmony::BackRounded => "a",
            VowelHarmony::FrontUnrounded | VowelHarmony::FrontRounded => "e",
        }
    }
}

/// English-to-Turkish phonetic tail properties for suffix harmony & consonant assimilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PronunciationProfile {
    pub harmony: VowelHarmony,
    /// Whether spoken pronunciation ends in a vowel (triggers buffer `y` / `n`).
    pub ends_in_vowel: bool,
    /// Whether spoken pronunciation ends in a voiceless consonant (`f,s,t,k,ç,ş,h,p` -> `t` instead of `d`).
    pub ends_in_voiceless: bool,
}

/// Synthetic lexicon word entry emitted by the tech generator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyntheticTechWord {
    pub word: String,
    pub flags: u8,
    /// Weight in the `Domain::Tech` unigram bucket so high-value forms survive pruning.
    pub weight: u64,
}

/// Synthetic TR+EN phrase (tokenized) injected into `Domain::Tech`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyntheticTechPhrase {
    pub tokens: Vec<String>,
    pub weight: u32,
}

/// 540+ distinct real technical English terms & acronyms spanning dev, cloud, infra, DB, AI/ML,
/// networking, security, frontend, backend, and systems engineering.
pub const BUILTIN_TECH_TERMS: &[&str] = &[
    // Core dev / Git / workflow
    "docker", "pr", "api", "sql", "ssh", "repo", "branch", "commit", "deploy", "merge",
    "timeout", "refactor", "endpoint", "container", "kubernetes", "pipeline", "build", "push",
    "pull", "debug", "cache", "token", "webhook", "server", "client", "backend", "frontend",
    "database", "schema", "query", "index", "thread", "async", "mutex", "buffer", "socket",
    "latency", "cluster", "pod", "node", "script", "plugin", "config", "env", "release",
    "hotfix", "issue", "sprint", "review", "lint", "test", "mock", "stub", "benchmark",
    "profile", "memory", "cpu", "gpu", "cuda", "onnx", "model", "prompt", "agent", "llm",
    "rag", "vector", "embedding", "json", "yaml", "toml", "http", "https", "rest", "grpc",
    "graphql", "oauth", "jwt", "tls", "ssl", "dns", "cdn", "vpc", "aws", "gcp", "azure",
    "linux", "windows", "macos", "rust", "cargo", "crate", "python", "typescript", "react",
    "nextjs", "postgres", "redis", "kafka", "nginx", "git", "github", "gitlab", "ci", "cd",
    "cli", "sdk", "ide", "ui", "ux", "dom", "css", "html", "wasm",
    // Version control & engineering process
    "rebase", "squash", "stash", "checkout", "clone", "fetch", "fork", "tag", "diff", "blame",
    "bisect", "patch", "revert", "rollback", "cherrypick", "upstream", "origin", "main",
    "master", "staging", "production", "prod", "dev", "sandbox", "canary", "bluegreen",
    "backlog", "ticket", "jira", "linear", "confluence", "notion", "slack", "discord",
    "standup", "retro", "roadmap", "milestone", "epic", "story", "subtask", "blocker",
    "triage", "oncall", "incident", "postmortem", "runbook", "playbook", "sla", "slo", "sli",
    "rfc", "adr", "poc", "mvp", "qa", "sre", "devops", "mlops", "devsecops", "changelog",
    "semver", "monorepo", "polyrepo", "submodule", "worktree", "artifact", "package",
    "registry", "mirror", "checksum", "lockfile", "workspace", "toolchain",
    // Languages, runtimes & ecosystems
    "javascript", "nodejs", "deno", "bun", "golang", "java", "kotlin", "swift", "csharp",
    "dotnet", "cpp", "clang", "llvm", "gcc", "msvc", "zig", "elixir", "erlang", "scala",
    "ruby", "php", "perl", "bash", "zsh", "powershell", "pwsh", "lua", "haskell", "ocaml",
    "dart", "flutter", "android", "ios", "xcode", "gradle", "maven", "npm", "pnpm", "yarn",
    "pip", "poetry", "conda", "venv", "pytest", "ruff", "mypy", "flake8", "black", "vite",
    "webpack", "esbuild", "rollup", "babel", "eslint", "prettier", "vitest", "jest",
    "playwright", "cypress", "storybook", "tailwind", "sass", "scss", "vue", "nuxt", "svelte",
    "angular", "astro", "remix", "solidjs", "electron", "tauri", "tokio", "axum", "actix",
    "serde", "clap", "tracing", "rayon", "crossbeam", "diesel", "sqlx", "seaorm", "fastapi",
    "django", "flask", "spring", "express", "nestjs", "prisma", "drizzle", "typeorm",
    // Cloud, containers & orchestration
    "dockerfile", "compose", "helm", "chart", "ingress", "egress", "namespace", "daemonset",
    "statefulset", "deployment", "replicaset", "configmap", "secret", "volume", "pvc", "pv",
    "kubelet", "kubectl", "kubeconfig", "istio", "envoy", "linkerd", "traefik", "haproxy",
    "caddy", "terraform", "opentofu", "ansible", "pulumi", "packer", "vagrant", "nomad",
    "consul", "vault", "argo", "argocd", "flux", "jenkins", "circleci", "buildkite",
    "actions", "runner", "workflow", "job", "step", "stage", "matrix", "lambda", "ec2",
    "eks", "ecs", "fargate", "s3", "rds", "dynamodb", "aurora", "sqs", "sns", "cloudfront",
    "route53", "iam", "kms", "alb", "nlb", "nat", "subnet", "gateway", "firewall", "waf",
    "cloudflare", "vercel", "netlify", "flyio", "heroku", "digitalocean", "hetzner",
    "k8s", "oci", "cri", "cni", "csi", "ebpf", "systemd", "journald", "cron", "cronjob",
    // Databases, storage & data engineering
    "postgresql", "mysql", "mariadb", "sqlite", "redb", "rocksdb", "leveldb", "mongodb",
    "cassandra", "scylla", "clickhouse", "snowflake", "bigquery", "duckdb", "elasticsearch",
    "opensearch", "meilisearch", "qdrant", "milvus", "pinecone", "weaviate", "pgvector",
    "memcached", "valkey", "rabbitmq", "nats", "pulsar", "spark", "flink", "airflow", "dbt",
    "parquet", "arrow", "avro", "protobuf", "flatbuffers", "msgpack", "cbor", "bson",
    "table", "column", "row", "tuple", "primary", "foreign", "constraint", "trigger",
    "view", "cursor", "transaction", "commitlog", "wal", "checkpoint", "snapshot", "backup",
    "restore", "replica", "replication", "shard", "sharding", "partition", "migration",
    "seed", "orm", "crud", "acid", "mvcc", "btree", "lsm", "bloom", "compaction", "vacuum",
    "deadlock", "isolation", "pool", "connection", "cursor", "pagination", "upsert", "join",
    // Networking, web & protocols
    "tcp", "udp", "quic", "http2", "http3", "websocket", "sse", "rpc", "jsonrpc", "soap",
    "mqtt", "amqp", "smtp", "imap", "ftp", "sftp", "scp", "rsync", "ip", "ipv4", "ipv6",
    "cidr", "bgp", "vpn", "wireguard", "tailscale", "proxy", "reverseproxy", "loadbalancer",
    "cors", "csrf", "xss", "ddos", "rate", "ratelimit", "throttle", "backoff", "retry",
    "circuitbreaker", "healthcheck", "liveness", "readiness", "heartbeat", "keepalive",
    "handshake", "cert", "certificate", "mtls", "x509", "acme", "letsencrypt", "hsts",
    "cookie", "session", "header", "payload", "body", "status", "redirect", "route",
    "router", "middleware", "controller", "handler", "resolver", "mutation", "subscription",
    "openapi", "swagger", "postman", "curl", "wget", "netcat", "tcpdump", "wireshark",
    // Security, auth & cryptography
    "auth", "authn", "authz", "oauth2", "oidc", "saml", "ldap", "sso", "mfa", "totp",
    "passkey", "webauthn", "rbac", "abac", "acl", "policy", "scope", "claim", "nonce",
    "salt", "hash", "hmac", "sha256", "blake3", "argon2", "bcrypt", "aes", "rsa", "ed25519",
    "ecdsa", "pubkey", "privkey", "keystore", "keychain", "tokenization", "encryption",
    "decryption", "cipher", "signature", "sandbox", "cve", "sbom", "pentest", "audit",
    "compliance", "zero", "zerotrust", "secretkey", "apikey",
    // Observability, logging & reliability
    "log", "logger", "logging", "metric", "metrics", "trace", "tracing", "span", "telemetry",
    "otel", "opentelemetry", "prometheus", "grafana", "loki", "tempo", "jaeger", "datadog",
    "sentry", "pagerduty", "alert", "alerting", "dashboard", "panel", "histogram", "gauge",
    "counter", "p50", "p95", "p99", "throughput", "qps", "rps", "tps", "iops", "bandwidth",
    "jitter", "bottleneck", "profiler", "flamegraph", "heap", "stack", "leak", "oom",
    "panic", "crash", "coredump", "stacktrace", "backtrace", "exception", "error", "warning",
    // AI / ML / NLP / Data Science
    "ai", "ml", "nlp", "cv", "ocr", "asr", "tts", "transformer", "attention", "tokenizer",
    "context", "checkpoint", "weights", "lora", "qlora", "finetune", "pretrain", "inference",
    "quantization", "int8", "fp16", "bf16", "gguf", "safetensors", "pytorch", "tensorflow",
    "jax", "keras", "numpy", "pandas", "polars", "scipy", "sklearn", "huggingface", "vllm",
    "ollama", "triton", "tensorrt", "opencl", "vulkan", "directx", "direct2d", "directwrite",
    "metal", "rocm", "tpu", "npu", "vram", "tensor", "matrix", "gradient", "loss", "epoch",
    "batch", "dataset", "corpus", "eval", "evaluation", "hallucination", "guardrail",
    "reranker", "retriever", "chunk", "chunking", "cosine", "hnsw", "faiss", "fst", "trie",
    "ngram", "bigram", "trigram", "fourgram", "pmi", "perplexity", "bleu", "rouge", "mcp",
    // Systems, OS, architecture & primitives
    "kernel", "syscall", "process", "daemon", "service", "worker", "scheduler", "dispatcher",
    "queue", "deque", "ringbuffer", "channel", "pipe", "fifo", "mmap", "shm", "ipc",
    "futex", "rwlock", "spinlock", "semaphore", "barrier", "atomic", "lockfree", "waitfree",
    "simd", "avx", "sse2", "neon", "x86", "arm64", "riscv", "abi", "ffi", "jni", "win32",
    "uia", "hwnd", "com", "dll", "exe", "elf", "pdb", "wsl", "ntfs", "ext4", "zfs", "nvme",
    "ssd", "hdd", "raid", "ram", "rom", "l1", "l2", "l3", "tlb", "page", "allocator",
    "jemalloc", "mimalloc", "arena", "slab", "pool", "gc", "jit", "aot", "ast", "ir",
    "bytecode", "lexer", "parser", "compiler", "linker", "loader", "runtime", "vm", "wasm",
    "hypervisor", "qemu", "kvm", "containerd", "runc", "podman",
    // Software design, frontend & general code terms
    "struct", "enum", "trait", "interface", "class", "object", "module", "namespace",
    "function", "method", "closure", "lambda", "callback", "promise", "future", "stream",
    "iterator", "generator", "decorator", "annotation", "macro", "generic", "template",
    "type", "subtype", "tuple", "slice", "array", "map", "hashmap", "btreemap", "hashset",
    "graph", "tree", "node", "edge", "vertex", "path", "file", "folder", "dir", "symlink",
    "stdin", "stdout", "stderr", "eof", "regex", "glob", "utf8", "ascii", "unicode", "nfc",
    "base64", "hex", "uuid", "ulid", "slug", "markdown", "xml", "csv", "tsv", "jsonl",
    "component", "hook", "state", "store", "redux", "context", "props", "render", "hydrate",
    "ssr", "csr", "ssg", "isr", "spa", "pwa", "canvas", "svg", "webgl", "webgpu", "shader",
    "layout", "grid", "flexbox", "modal", "dialog", "tooltip", "dropdown", "toast", "navbar",
    "sidebar", "theme", "darkmode", "dpi", "pixel", "frame", "fps", "vsync", "hotkey",
    "shortcut", "clipboard", "caret", "overlay", "tray", "widget", "adapter", "wrapper",
    "factory", "singleton", "builder", "observer", "strategy", "proxy", "facade", "bridge",
    "command", "event", "listener", "emitter", "bus", "broker", "producer", "consumer",
    "subscriber", "publisher", "sync", "webhook", "polling", "debounce", "throttle",
    "memoize", "cachehit", "cachemiss", "ttl", "lru", "lfu", "eviction", "invalidation",
    "flag", "featureflag", "abtest", "rollout", "fallback", "override", "default", "preset",
    "fixture", "snapshot", "assertion", "coverage", "fuzz", "fuzzer", "sanitizer", "miri",
    "clippy", "rustfmt", "rustup", "docs", "readme", "license", "manifest", "bundle",
];

/// Deduplicated canonical list of built-in + optional external technical terms.
pub fn collect_tech_terms(extra_terms: &[String]) -> Vec<String> {
    let mut seen = HashSet::with_capacity(BUILTIN_TECH_TERMS.len() + extra_terms.len());
    let mut out = Vec::with_capacity(BUILTIN_TECH_TERMS.len() + extra_terms.len());

    for &raw in BUILTIN_TECH_TERMS {
        let norm = tr_to_lowercase(raw);
        if is_valid_clean_token(&norm) && !norm.contains('\'') && seen.insert(norm.clone()) {
            out.push(norm);
        }
    }
    for raw in extra_terms {
        let norm = tr_to_lowercase(raw);
        if is_valid_clean_token(&norm) && !norm.contains('\'') && seen.insert(norm.clone()) {
            out.push(norm);
        }
    }
    out
}

/// Determines the English-to-Turkish pronunciation profile for Turkish apostrophe suffixation.
pub fn pronunciation_profile(term: &str) -> PronunciationProfile {
    use VowelHarmony::*;

    // Explicit table for common acronyms & irregular English spellings.
    match term {
        // Prompt-required flagship examples & acronyms
        "docker" | "container" | "server" | "cluster" | "router" | "worker" | "runner"
        | "builder" | "handler" | "logger" | "tracer" | "parser" | "lexer" | "linker"
        | "loader" | "compiler" | "bundler" | "linter" | "formatter" | "profiler"
        | "debugger" | "scheduler" | "dispatcher" | "allocator" | "monitor" | "operator"
        | "provider" | "consumer" | "producer" | "broker" | "driver" | "adapter"
        | "wrapper" | "observer" | "listener" | "resolver" | "controller" | "renderer"
        | "shader" | "header" | "footer" | "layer" | "buffer" | "cipher" | "trigger"
        | "counter" | "timer" | "pointer" | "vector" | "tensor" | "factor" | "mirror"
        | "folder" | "helper" | "fuzzer" | "sanitizer" | "reranker" | "retriever"
        | "tokenizer" | "transformer" | "hypervisor" | "manager" | "loadbalancer"
        | "circuitbreaker" => PronunciationProfile {
            harmony: BackUnrounded,
            ends_in_vowel: false,
            ends_in_voiceless: false,
        },
        "pr" | "mr" | "ir" | "cr" | "sr" | "ocr" | "asr" | "ssr" | "csr" | "isr" | "dir"
        | "var" | "tar" | "jar" | "navbar" | "sidebar" => PronunciationProfile {
            harmony: BackUnrounded,
            ends_in_vowel: false,
            ends_in_voiceless: false,
        },
        "api" | "cli" | "ui" | "cd" | "ci" | "dpi" | "abi" | "ffi" | "jni" | "gui" | "tui"
        | "cri" | "cni" | "csi" | "sli" | "spi" | "uri" | "url" | "pki" | "vdi" | "mdi"
        | "proxy" | "query" | "retry" | "memory" | "binary" | "canary" | "policy"
        | "registry" | "latency" | "sentry" | "caddy" | "ruby" | "scrapy" | "factory"
        | "library" | "entry" | "body" | "copy" | "key" | "apikey" | "secretkey"
        | "pubkey" | "privkey" | "passkey" | "gateway" | "overlay" | "tray" | "array"
        | "deploy" | "relay" | "delay" | "alloy" | "envoy" => {
            let ends_in_vowel = !matches!(
                term,
                "key" | "apikey" | "secretkey" | "pubkey" | "privkey" | "passkey" | "gateway"
                    | "overlay" | "tray" | "array" | "deploy" | "relay" | "delay" | "alloy"
                    | "envoy"
            );
            let harmony = match term {
                "gateway" | "overlay" | "tray" | "array" | "relay" | "delay" => BackUnrounded,
                "deploy" | "alloy" | "envoy" => BackRounded,
                _ => FrontUnrounded,
            };
            PronunciationProfile {
                harmony,
                ends_in_vowel,
                ends_in_voiceless: false,
            }
        }
        "sql" | "ssl" | "tls" | "dns" | "cdn" | "vpc" | "aws" | "gcp" | "llm" | "ide" | "sdk"
        | "jwt" | "html" | "css" | "dom" | "orm" | "xml" | "csv" | "tsv" | "npm" | "pnpm"
        | "mvn" | "sre" | "cve" | "ttl" | "env" | "dev" | "venv" | "helm" | "redis"
        | "nginx" | "git" | "endpoint" | "commit" | "branch" | "cache" | "index" | "client"
        | "backend" | "frontend" | "thread" | "mutex" | "event" | "service" | "agent"
        | "widget" | "ticket" | "sprint" | "lint" | "test" | "script" | "config" | "prefix"
        | "suffix" | "metric" | "metrics" | "tracing" | "plugin" | "build" | "review"
        | "issue" | "merge" | "release" | "hotfix" | "profile" | "debug" => {
            let ends_in_vowel = matches!(term, "jwt" | "ide" | "sre" | "cve" | "issue");
            let harmony = match term {
                "issue" => BackRounded,
                "debug" => BackUnrounded,
                "build" | "review" => FrontUnrounded,
                "dom" => BackRounded,
                "vpc" | "gcp" | "ide" | "jwt" | "sre" | "cve" => FrontUnrounded,
                _ => FrontUnrounded,
            };
            let ends_in_voiceless = !ends_in_vowel
                && matches!(
                    term,
                    "tls" | "dns" | "aws" | "gcp" | "sdk" | "css" | "redis" | "nginx" | "git"
                        | "endpoint" | "commit" | "branch" | "cache" | "index" | "client"
                        | "event" | "service" | "agent" | "widget" | "ticket" | "sprint"
                        | "lint" | "test" | "script" | "prefix" | "suffix" | "metric"
                        | "metrics" | "hotfix" | "vpc"
                );
            PronunciationProfile {
                harmony,
                ends_in_vowel,
                ends_in_voiceless,
            }
        }
        "http" | "https" | "tcp" | "udp" | "ip" | "rpc" | "grpc" | "mcp" | "scp" | "ftp"
        | "sftp" | "smtp" | "imap" | "ldap" | "php" | "app" | "heap" | "step" | "map"
        | "hashmap" | "btreemap" | "configmap" | "clap" => PronunciationProfile {
            harmony: match term {
                "http" | "https" | "tcp" | "udp" | "ip" | "rpc" | "grpc" | "mcp" | "scp"
                | "ftp" | "sftp" | "smtp" | "php" | "heap" | "step" => FrontUnrounded,
                _ => BackUnrounded,
            },
            ends_in_vowel: matches!(
                term,
                "http" | "tcp" | "udp" | "ip" | "rpc" | "grpc" | "mcp" | "scp" | "ftp" | "sftp"
                    | "smtp" | "php"
            ),
            ends_in_voiceless: !matches!(
                term,
                "http" | "tcp" | "udp" | "ip" | "rpc" | "grpc" | "mcp" | "scp" | "ftp" | "sftp"
                    | "smtp" | "php"
            ),
        },
        "ssh" | "bash" | "zsh" | "pwsh" | "push" | "stash" | "hash" | "crash" | "flush"
        | "refresh" => PronunciationProfile {
            harmony: match term {
                "push" | "flush" => BackRounded,
                _ => BackUnrounded,
            },
            ends_in_vowel: false,
            ends_in_voiceless: true,
        },
        "repo" | "argo" | "cargo" | "tokio" | "astro" | "deno" | "metro" | "retro" | "sso"
        | "slo" | "io" | "fifo" | "zero" | "nano" | "macro" | "mono" | "django" | "mongo"
        | "gpu" | "cpu" | "tpu" | "npu" | "lru" | "lfu" | "ubuntu" => PronunciationProfile {
            harmony: BackRounded,
            ends_in_vowel: true,
            ends_in_voiceless: false,
        },
        "node" | "pod" | "code" | "mode" | "blob" | "job" | "cron" | "cronjob" | "log"
        | "port" | "fork" | "mock" | "lock" | "block" | "socket" | "dockerd" | "post"
        | "host" | "root" | "boot" | "pool" | "tool" | "loop" | "hook" | "store" | "core"
        | "score" | "scope" | "clone" | "cloud" | "route" | "group" | "timeout" | "rollout"
        | "stdout" | "layout" | "linux" | "rust" | "stub" | "sub" | "pubsub" | "hub"
        | "github" | "run" | "bun" | "pull" | "full" | "null" | "struct" | "chunk"
        | "dump" | "bump" | "curl" | "tuple" | "module" | "bundle" | "queue" | "value" => {
            let ends_in_vowel = matches!(term, "queue" | "value");
            let harmony = match term {
                "rust" | "stub" | "sub" | "pubsub" | "hub" | "github" | "run" | "bun"
                | "struct" | "chunk" | "dump" | "bump" | "bundle" => BackUnrounded,
                "module" | "queue" | "value" => FrontRounded,
                "socket" => FrontUnrounded,
                _ => BackRounded,
            };
            let ends_in_voiceless = !ends_in_vowel
                && matches!(
                    term,
                    "port" | "fork" | "mock" | "lock" | "block" | "socket" | "post" | "host"
                        | "root" | "boot" | "loop" | "hook" | "scope" | "route" | "group"
                        | "timeout" | "rollout" | "stdout" | "layout" | "linux" | "rust"
                        | "struct" | "chunk" | "dump" | "bump"
                );
            PronunciationProfile {
                harmony,
                ends_in_vowel,
                ends_in_voiceless,
            }
        }
        "json" | "python" | "token" | "daemon" | "session" | "version" | "action" | "actions"
        | "option" | "region" | "function" | "exception" | "migration" | "partition"
        | "mutation" | "assertion" | "pagination" | "eviction" | "invalidation"
        | "quantization" | "evaluation" | "hallucination" | "tokenization" | "encryption"
        | "decryption" | "replication" | "compaction" | "transaction" | "connection"
        | "isolation" | "subscription" | "annotation" | "pipeline" | "database" | "schema"
        | "cuda" | "rag" | "yaml" | "toml" | "wasm" | "graphql" | "oauth" | "oauth2"
        | "qa" | "sla" | "mfa" | "spa" | "pwa" | "lora" | "qlora" | "kafka"
        | "scala" | "lua" | "java" | "prisma" | "grafana" | "cassandra" | "scylla"
        | "aurora" | "lambda" | "data" | "arena" | "replica" | "infra" => {
            let ends_in_vowel = matches!(
                term,
                "schema" | "cuda" | "qa" | "sla" | "mfa" | "spa" | "pwa" | "lora" | "qlora"
                    | "kafka" | "scala" | "lua" | "java" | "prisma" | "grafana" | "cassandra"
                    | "scylla" | "aurora" | "lambda" | "data" | "arena" | "replica" | "infra"
            );
            let ends_in_voiceless = matches!(term, "actions" | "database" | "oauth");
            PronunciationProfile {
                harmony: BackUnrounded,
                ends_in_vowel,
                ends_in_voiceless,
            }
        }
        "kubernetes" | "postgres" | "postgresql" | "typescript" | "javascript" | "react"
        | "nextjs" | "nodejs" | "svelte" | "vue" | "vite" | "webpack" | "esbuild" | "gradle"
        | "maven" | "pytest" | "jest" | "vitest" | "playwright" | "cypress" | "tailwind"
        | "electron" | "tauri" | "axum" | "actix" | "serde" | "rayon" | "diesel" | "sqlx"
        | "fastapi" | "flask" | "spring" | "express" | "nestjs" | "drizzle" | "sqlite"
        | "redb" | "rocksdb" | "mongodb" | "clickhouse" | "duckdb" | "qdrant" | "milvus"
        | "pinecone" | "weaviate" | "memcached" | "valkey" | "rabbitmq" | "nats" | "spark"
        | "flink" | "airflow" | "dbt" | "parquet" | "arrow" | "protobuf" | "onnx"
        | "pytorch" | "tensorflow" | "numpy" | "pandas" | "polars" | "huggingface" | "vllm"
        | "ollama" | "triton" | "vulkan" | "directx" | "metal" | "windows" | "macos"
        | "azure" | "vercel" | "netlify" | "cloudflare" | "terraform" | "ansible" | "pulumi"
        | "jenkins" | "prometheus" | "loki" | "tempo" | "jaeger" | "datadog" | "gitlab" => {
            heuristic_pronunciation(term)
        }
        _ => heuristic_pronunciation(term),
    }
}

fn heuristic_pronunciation(term: &str) -> PronunciationProfile {
    use VowelHarmony::*;

    let bytes = term.as_bytes();
    if bytes.is_empty() {
        return PronunciationProfile {
            harmony: FrontUnrounded,
            ends_in_vowel: false,
            ends_in_voiceless: false,
        };
    }

    // English -er / -or / -ar agentive endings are pronounced with back unrounded vowel in Turkish (`-ır`)
    if term.len() > 3 && (term.ends_with("er") || term.ends_with("or") || term.ends_with("ar")) {
        return PronunciationProfile {
            harmony: BackUnrounded,
            ends_in_vowel: false,
            ends_in_voiceless: false,
        };
    }

    // English -tion / -sion endings (`-şın`)
    if term.ends_with("tion") || term.ends_with("sion") {
        return PronunciationProfile {
            harmony: BackUnrounded,
            ends_in_vowel: false,
            ends_in_voiceless: false,
        };
    }

    // English consonant + -y (`proxy`, `query`, `latency`) -> spoken `-i`
    if term.len() >= 2 && term.ends_with('y') {
        let prev = bytes[bytes.len() - 2];
        if !matches!(prev, b'a' | b'e' | b'i' | b'o' | b'u') {
            return PronunciationProfile {
                harmony: FrontUnrounded,
                ends_in_vowel: true,
                ends_in_voiceless: false,
            };
        }
    }

    // English silent trailing `-e` (e.g. `pipeline`, `file`, `type`, `route`, `service`, `crate`, `scale`)
    let effective = if term.len() >= 3
        && term.ends_with('e')
        && !term.ends_with("ee")
        && !term.ends_with("ue")
        && !term.ends_with("ie")
        && !term.ends_with("le")
        && !term.ends_with("re")
        && !matches!(bytes[bytes.len() - 2], b'a' | b'e' | b'i' | b'o' | b'u')
    {
        &term[..term.len() - 1]
    } else {
        term
    };

    let last_ch = effective.chars().next_back().unwrap_or('a');
    let ends_in_vowel = matches!(last_ch, 'a' | 'e' | 'i' | 'ı' | 'o' | 'ö' | 'u' | 'ü');

    let ends_in_voiceless = if ends_in_vowel {
        false
    } else {
        matches!(last_ch, 'f' | 's' | 't' | 'k' | 'ç' | 'ş' | 'h' | 'p' | 'x')
            || effective.ends_with("ch")
            || effective.ends_with("sh")
            || effective.ends_with("ck")
            || effective.ends_with("ss")
    };

    // Determine vowel harmony from last vowel in `effective`
    let last_vowel = effective
        .chars()
        .rev()
        .find(|&c| matches!(c, 'a' | 'e' | 'i' | 'ı' | 'o' | 'ö' | 'u' | 'ü'));

    let harmony = match last_vowel {
        Some('a' | 'ı') => BackUnrounded,
        Some('o' | 'u') => BackRounded,
        Some('ö' | 'ü') => FrontRounded,
        Some('e' | 'i') => FrontUnrounded,
        // Pure consonant acronyms (e.g. `k8s`, `vllm`, `grpc`, `jwt`, `db`)
        _ => {
            if matches!(last_ch, 'r' | 'k' | 'h') {
                BackUnrounded
            } else {
                FrontUnrounded
            }
        }
    };

    PronunciationProfile {
        harmony,
        ends_in_vowel,
        ends_in_voiceless,
    }
}

/// Generates the 5 canonical Turkish case-inflected apostrophe forms for a technical term:
/// accusative (`'ı/'i/'u/'ü/'yı/...`), locative (`'da/'de/'ta/'te`), ablative (`'dan/'den/'tan/'ten`),
/// dative (`'a/'e/'ya/'ye`), and genitive (`'ın/'in/'un/'ün/'nın/...`).
pub fn inflect_tech_term(term: &str) -> Vec<String> {
    let norm = tr_to_lowercase(term);
    if norm.is_empty() || norm.contains('\'') {
        return Vec::new();
    }
    let prof = pronunciation_profile(&norm);
    let v4 = prof.harmony.four_way();
    let v2 = prof.harmony.two_way();
    let buf_acc = if prof.ends_in_vowel { "y" } else { "" };
    let buf_gen = if prof.ends_in_vowel { "n" } else { "" };
    let loc_c = if prof.ends_in_voiceless { "t" } else { "d" };

    vec![
        format!("{norm}'{buf_acc}{v4}"),     // accusative: docker'ı, pr'ı, api'yi
        format!("{norm}'{loc_c}{v2}"),       // locative:   docker'da, pr'da, api'de, commit'te
        format!("{norm}'{loc_c}{v2}n"),      // ablative:   docker'dan, pr'dan, api'den, commit'ten
        format!("{norm}'{buf_acc}{v2}"),     // dative:     docker'a, pr'a, api'ye
        format!("{norm}'{buf_gen}{v4}n"),    // genitive:   docker'ın, pr'ın, api'nin
    ]
}

/// Generates all synthetic base + apostrophe-inflected lexicon entries for the full tech term set.
pub fn generate_synthetic_tech_words(extra_terms: &[String]) -> Vec<SyntheticTechWord> {
    let terms = collect_tech_terms(extra_terms);
    let mut out = Vec::with_capacity(terms.len() * 6);

    // Core high-priority terms get extra weight so they rank strongly in Domain::Tech.
    let core_boost: HashSet<&str> = [
        "docker", "pr", "api", "sql", "ssh", "repo", "branch", "commit", "deploy", "merge",
        "timeout", "refactor", "endpoint", "container", "kubernetes", "pipeline", "build", "push",
        "pull", "debug", "cache", "token", "webhook", "server", "client", "backend", "frontend",
        "database", "schema", "query", "index", "thread", "async", "latency", "cluster", "pod",
        "node", "script", "plugin", "config", "release", "hotfix", "issue", "sprint", "review",
        "lint", "test", "rust", "cargo", "crate", "python", "typescript", "react", "postgres",
        "redis", "kafka", "nginx", "git", "github", "gitlab", "json", "yaml", "toml", "http",
        "https", "rest", "grpc", "graphql", "oauth", "jwt", "llm", "rag", "prompt", "agent",
    ]
    .into_iter()
    .collect();

    for term in terms {
        let base_weight = if core_boost.contains(term.as_str()) {
            24
        } else {
            8
        };
        out.push(SyntheticTechWord {
            word: term.clone(),
            flags: IS_TECH_SYNTHETIC,
            weight: base_weight,
        });

        let inflected_weight = if core_boost.contains(term.as_str()) {
            16
        } else {
            4
        };
        for form in inflect_tech_term(&term) {
            if is_valid_clean_token(&form) {
                out.push(SyntheticTechWord {
                    word: form,
                    flags: IS_TECH_SYNTHETIC | HAS_APOSTROPHE,
                    weight: inflected_weight,
                });
            }
        }
    }

    out
}

/// Generates realistic TR+EN auxiliary-verb bigrams, trigrams, and fourgrams for `Domain::Tech`.
pub fn generate_synthetic_tech_phrases() -> Vec<SyntheticTechPhrase> {
    let mut phrases = Vec::new();

    // 1. `<en_action> + <tr_etmek_form>` bigrams
    let etmek_verbs = [
        "merge", "deploy", "refactor", "debug", "review", "test", "build", "rebase", "squash",
        "revert", "rollback", "release", "lint", "profile", "benchmark", "mock", "patch",
        "migrate", "scale", "restart", "reload", "compile", "publish", "sync", "fetch", "clone",
        "checkout", "stash", "fork", "triage", "monitor", "trace", "cache", "index", "shard",
        "backup", "restore", "audit", "throttle", "proxy", "route", "parse", "encode", "decode",
        "hash", "stream", "batch", "retry", "debounce", "memoize", "hydrate", "render",
    ];
    let etmek_forms = [
        ("etmek", 12u32),
        ("ettim", 18),
        ("ettik", 16),
        ("edelim", 20),
        ("ediyorum", 16),
        ("ediyoruz", 14),
        ("ederim", 10),
        ("edildi", 10),
        ("edilecek", 8),
    ];
    for verb in etmek_verbs {
        for &(aux, w) in &etmek_forms {
            phrases.push(SyntheticTechPhrase {
                tokens: vec![verb.to_owned(), aux.to_owned()],
                weight: w,
            });
        }
    }

    // 2. `<en_noun> + <atmak / almak / çekmek>` realistic Turkish dev collocations
    let atmak_terms = ["push", "commit", "ping", "request", "curl", "tag", "patch", "pr"];
    for term in atmak_terms {
        for &(aux, w) in &[("attım", 18u32), ("attık", 14), ("atalım", 14), ("atıyorum", 12)] {
            phrases.push(SyntheticTechPhrase {
                tokens: vec![term.to_owned(), aux.to_owned()],
                weight: w,
            });
        }
    }

    let almak_terms = ["build", "backup", "snapshot", "dump", "log", "trace", "profile", "release"];
    for term in almak_terms {
        for &(aux, w) in &[("aldım", 16u32), ("aldık", 14), ("alalım", 12), ("alıyorum", 12)] {
            phrases.push(SyntheticTechPhrase {
                tokens: vec![term.to_owned(), aux.to_owned()],
                weight: w,
            });
        }
    }

    let cekmek_terms = ["pull", "fetch", "clone", "branch", "log", "data"];
    for term in cekmek_terms {
        for &(aux, w) in &[("çektim", 14u32), ("çektik", 12), ("çekelim", 12)] {
            phrases.push(SyntheticTechPhrase {
                tokens: vec![term.to_owned(), aux.to_owned()],
                weight: w,
            });
        }
    }

    // 3. Realistic TR+EN multi-word sentences (generating rich trigrams & fourgrams)
    let rich_sentences: &[(&[&str], u32)] = &[
        (&["docker'ı", "ayağa", "kaldırdım"], 24),
        (&["docker'ı", "yeniden", "başlattım"], 18),
        (&["docker'da", "sorunsuz", "çalışıyor"], 20),
        (&["docker'dan", "log", "aldım"], 16),
        (&["docker'a", "yeni", "image", "attım"], 14),
        (&["pr'ı", "merge", "edelim"], 28),
        (&["pr'ı", "merge", "ettim"], 24),
        (&["pr'ı", "review", "ettim"], 24),
        (&["pr'ı", "review", "edelim"], 22),
        (&["pr'da", "birkaç", "yorum", "bıraktım"], 18),
        (&["pr'a", "yeni", "commit", "attım"], 18),
        (&["api'nin", "latency", "değerini", "debug", "ediyorum"], 24),
        (&["api'nin", "latency", "süresi", "düştü"], 18),
        (&["api'yi", "production'a", "deploy", "ettik"], 20),
        (&["api'de", "timeout", "hatası", "alıyorum"], 20),
        (&["branch'i", "rebase", "edelim"], 18),
        (&["branch'i", "merge", "ettim"], 18),
        (&["branch'te", "test", "edelim"], 16),
        (&["commit", "attım", "push", "attım"], 18),
        (&["build", "aldım", "deploy", "ettim"], 18),
        (&["pipeline'ı", "yeniden", "çalıştırdım"], 18),
        (&["pipeline'da", "testler", "geçti"], 16),
        (&["cache'i", "temizledik", "şimdi", "hızlı"], 16),
        (&["cache'te", "eski", "veri", "kalmış"], 14),
        (&["endpoint'i", "test", "ettim"], 18),
        (&["endpoint'te", "hata", "var"], 16),
        (&["container'ı", "restart", "ettim"], 18),
        (&["container'da", "memory", "sızıntısı", "var"], 16),
        (&["cluster'ı", "güncelledik"], 16),
        (&["pod'u", "yeniden", "başlattık"], 16),
        (&["database'de", "index", "ekledim"], 16),
        (&["schema'yı", "güncelledim"], 16),
        (&["token'ı", "yeniledim"], 16),
        (&["server'ı", "yeniden", "başlattım"], 16),
        (&["server'da", "cpu", "kullanımı", "arttı"], 16),
        (&["repo'yu", "clone", "ettim"], 16),
        (&["repo'ya", "push", "attım"], 16),
        (&["issue'yu", "kapattım"], 14),
        (&["hotfix", "çıktık", "deploy", "ettik"], 16),
        (&["refactor", "edelim", "sonra", "test", "edelim"], 16),
        (&["rust", "crate'ini", "derledim"], 14),
        (&["cargo", "test", "çalıştırdım"], 18),
        (&["cargo", "clippy", "temiz", "geçti"], 16),
        (&["sql", "sorgusunu", "optimize", "ettim"], 16),
        (&["ssh", "bağlantısı", "timeout", "verdi"], 16),
        (&["webhook", "isteğini", "debug", "ediyorum"], 14),
        (&["kubernetes", "pod'ları", "hazır"], 14),
        (&["redis", "cache'i", "temizledim"], 16),
        (&["postgres", "migration'ı", "çalıştırdım"], 16),
        (&["staging'de", "test", "edelim"], 16),
        (&["production'a", "deploy", "ettim"], 20),
        (&["production'a", "deploy", "ettik"], 20),
    ];

    for &(toks, weight) in rich_sentences {
        phrases.push(SyntheticTechPhrase {
            tokens: toks.iter().map(|&s| s.to_owned()).collect(),
            weight,
        });
    }

    phrases
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_tech_terms_exceeds_500_distinct_valid_entries() {
        let terms = collect_tech_terms(&[]);
        assert!(
            terms.len() >= 500,
            "expected >= 500 distinct built-in tech terms, got {}",
            terms.len()
        );
        for t in &terms {
            assert!(
                is_valid_clean_token(t),
                "built-in tech term failed clean validation: {t}"
            );
        }
    }

    #[test]
    fn turkish_vowel_harmony_and_consonant_assimilation_on_english_terms() {
        assert_eq!(
            inflect_tech_term("docker"),
            vec![
                "docker'ı",
                "docker'da",
                "docker'dan",
                "docker'a",
                "docker'ın"
            ]
        );
        assert_eq!(
            inflect_tech_term("pr"),
            vec!["pr'ı", "pr'da", "pr'dan", "pr'a", "pr'ın"]
        );
        assert_eq!(
            inflect_tech_term("api"),
            vec!["api'yi", "api'de", "api'den", "api'ye", "api'nin"]
        );
        assert_eq!(
            inflect_tech_term("commit"),
            vec![
                "commit'i",
                "commit'te",
                "commit'ten",
                "commit'e",
                "commit'in"
            ]
        );
        assert_eq!(
            inflect_tech_term("repo"),
            vec!["repo'yu", "repo'da", "repo'dan", "repo'ya", "repo'nun"]
        );
        assert_eq!(
            inflect_tech_term("gpu"),
            vec!["gpu'yu", "gpu'da", "gpu'dan", "gpu'ya", "gpu'nun"]
        );
    }

    #[test]
    fn synthetic_words_carry_required_flags() {
        let words = generate_synthetic_tech_words(&[]);
        let docker_acc = words
            .iter()
            .find(|w| w.word == "docker'ı")
            .expect("docker'ı missing");
        assert_eq!(docker_acc.flags, IS_TECH_SYNTHETIC | HAS_APOSTROPHE);

        let pr_acc = words
            .iter()
            .find(|w| w.word == "pr'ı")
            .expect("pr'ı missing");
        assert_eq!(pr_acc.flags, IS_TECH_SYNTHETIC | HAS_APOSTROPHE);

        let docker_base = words
            .iter()
            .find(|w| w.word == "docker")
            .expect("docker missing");
        assert_eq!(docker_base.flags, IS_TECH_SYNTHETIC);
    }

    #[test]
    fn extra_tech_terms_extend_builtin_set() {
        let extra = vec!["mycustomtool".to_owned(), "docker".to_owned()];
        let base_len = collect_tech_terms(&[]).len();
        let extended = collect_tech_terms(&extra);
        assert_eq!(extended.len(), base_len + 1);
        assert!(extended.contains(&"mycustomtool".to_owned()));
    }
}
