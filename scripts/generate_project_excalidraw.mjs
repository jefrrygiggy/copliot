import fs from "node:fs";

const output = process.argv[2];
if (!output) throw new Error("output path required");

let seq = 0;
const elements = [];
const now = Date.now();
const palette = {
  blue: "#dbeafe",
  cyan: "#cffafe",
  green: "#dcfce7",
  yellow: "#fef3c7",
  orange: "#ffedd5",
  purple: "#f3e8ff",
  red: "#fee2e2",
  gray: "#f1f5f9",
  white: "#ffffff",
  ink: "#1f2937",
  muted: "#64748b",
};

function base(id, type, x, y, width, height, extra = {}) {
  return {
    id,
    type,
    x,
    y,
    width,
    height,
    angle: 0,
    strokeColor: palette.ink,
    backgroundColor: "transparent",
    fillStyle: "solid",
    strokeWidth: 2,
    strokeStyle: "solid",
    roughness: 1,
    opacity: 100,
    groupIds: [],
    frameId: null,
    index: `a${String(seq++).padStart(4, "0")}`,
    roundness: null,
    seed: 1000 + seq * 97,
    version: 1,
    versionNonce: 2000 + seq * 193,
    isDeleted: false,
    boundElements: null,
    updated: now,
    link: null,
    locked: false,
    ...extra,
  };
}

function text(id, x, y, width, height, value, opts = {}) {
  const fontSize = opts.fontSize ?? 20;
  elements.push(base(id, "text", x, y, width, height, {
    strokeColor: opts.color ?? palette.ink,
    backgroundColor: "transparent",
    fillStyle: "solid",
    strokeWidth: 1,
    roughness: 0,
    fontSize,
    fontFamily: opts.fontFamily ?? 2,
    text: value,
    textAlign: opts.align ?? "center",
    verticalAlign: opts.valign ?? "middle",
    containerId: null,
    originalText: value,
    autoResize: false,
    lineHeight: opts.lineHeight ?? 1.25,
  }));
}

function box(id, x, y, width, height, label, fill, opts = {}) {
  elements.push(base(`${id}-box`, "rectangle", x, y, width, height, {
    backgroundColor: fill,
    strokeColor: opts.stroke ?? palette.ink,
    strokeWidth: opts.strokeWidth ?? 2,
    strokeStyle: opts.strokeStyle ?? "solid",
    roughness: opts.roughness ?? 1,
    opacity: opts.opacity ?? 100,
    roundness: { type: 3 },
  }));
  text(`${id}-text`, x + 8, y + 5, width - 16, height - 10, label, {
    fontSize: opts.fontSize ?? 18,
    color: opts.textColor ?? palette.ink,
    align: opts.align ?? "center",
  });
}

function section(id, x, y, width, height, title, fill, subtitle = "") {
  elements.push(base(`${id}-area`, "rectangle", x, y, width, height, {
    backgroundColor: fill,
    strokeColor: palette.muted,
    strokeWidth: 2,
    strokeStyle: "dashed",
    roughness: 0,
    opacity: 48,
    roundness: { type: 3 },
  }));
  text(`${id}-title`, x + 18, y + 10, 360, 34, title, { fontSize: 24, align: "left" });
  if (subtitle) text(`${id}-sub`, x + 390, y + 12, width - 410, 30, subtitle, { fontSize: 15, color: palette.muted, align: "right" });
}

function arrow(id, x1, y1, x2, y2, label = "", opts = {}) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  elements.push(base(id, "arrow", x1, y1, Math.abs(dx), Math.abs(dy), {
    strokeColor: opts.color ?? palette.muted,
    strokeWidth: opts.strokeWidth ?? 2,
    strokeStyle: opts.strokeStyle ?? "solid",
    roughness: opts.roughness ?? 1,
    points: [[0, 0], [dx, dy]],
    lastCommittedPoint: null,
    startBinding: null,
    endBinding: null,
    startArrowhead: null,
    endArrowhead: opts.endArrowhead ?? "arrow",
    elbowed: false,
  }));
  if (label) {
    const lx = (x1 + x2) / 2 - 70;
    const ly = (y1 + y2) / 2 - 18;
    text(`${id}-label`, lx, ly, 140, 30, label, { fontSize: 14, color: opts.color ?? palette.muted });
  }
}

function note(id, x, y, width, height, value, fill = palette.yellow) {
  box(id, x, y, width, height, value, fill, { fontSize: 15, strokeStyle: "dashed", roughness: 0 });
}

// Title and legend
text("title", 80, 30, 2120, 58, "Enterprise Knowledge Copilot｜可信 RAG 全链路", { fontSize: 36, align: "left" });
text("subtitle", 80, 88, 2120, 34, "FastAPI · LangGraph · LlamaIndex · MySQL · Redis · RabbitMQ · Milvus · MinIO", { fontSize: 19, color: palette.muted, align: "left" });
box("legend-business", 1540, 38, 150, 42, "业务主链", palette.blue, { fontSize: 15 });
box("legend-data", 1700, 38, 150, 42, "数据 / AI", palette.cyan, { fontSize: 15 });
box("legend-sec", 1860, 38, 150, 42, "权限防线", palette.red, { fontSize: 15 });
box("legend-rel", 2020, 38, 150, 42, "可靠性", palette.orange, { fontSize: 15 });

// 1. Entry / architecture
section("entry", 70, 140, 2140, 185, "① 请求入口与职责边界", palette.blue, "Router 只处理 HTTP；Service 编排用例；LangGraph 管状态；LlamaIndex 管文档访问");
box("employee", 110, 210, 190, 72, "内部员工\nBrowser / MCP", palette.blue);
box("vue", 370, 210, 190, 72, "Vue 3\nJWT · SSE", palette.blue);
box("api", 630, 210, 190, 72, "FastAPI\n验证 · DI", palette.blue);
box("service", 890, 210, 210, 72, "Application Service\nUoW · Repository Port", palette.blue, { fontSize: 17 });
box("graph", 1180, 210, 200, 72, "LangGraph\n状态机 · Checkpoint", palette.purple, { fontSize: 17 });
box("li", 1460, 210, 210, 72, "LlamaIndex\nIngest · Retrieval", palette.cyan);
box("answer", 1750, 210, 190, 72, "LLM + 引用\nToken SSE", palette.green);
box("observe", 2010, 210, 160, 72, "Prometheus\nLangSmith", palette.gray, { fontSize: 16 });
arrow("e1", 300, 246, 370, 246); arrow("e2", 560, 246, 630, 246); arrow("e3", 820, 246, 890, 246);
arrow("e4", 1100, 246, 1180, 246); arrow("e5", 1380, 246, 1460, 246); arrow("e6", 1670, 246, 1750, 246); arrow("e7", 1940, 246, 2010, 246, "trace", { strokeStyle: "dashed" });

// 2. Ingestion
section("ingest", 70, 350, 2140, 310, "② 文档上传与可靠异步入库", palette.orange, "HTTP 快速返回 document_id；parse → embed → index 全部异步");
box("upload", 105, 420, 170, 68, "PDF / DOCX\nMD / TXT", palette.blue);
box("validate", 330, 420, 210, 68, "前置校验\n类型 · MIME · 大小\nZIP bomb · SHA-256", palette.red, { fontSize: 15 });
box("minio", 595, 420, 190, 68, "MinIO 原件\nstable object_key", palette.cyan, { fontSize: 16 });
box("dbtx", 840, 408, 260, 92, "MySQL 单事务\nDocument + 初始 ACL\n+ document.parse Outbox", palette.orange, { fontSize: 16 });
box("dispatcher", 1160, 408, 230, 92, "Outbox Dispatcher\nSKIP LOCKED\nPublisher Confirm", palette.orange, { fontSize: 16 });
box("rabbit", 1450, 420, 190, 68, "RabbitMQ\nDurable + Persistent", palette.orange, { fontSize: 16 });
box("parse", 1700, 420, 145, 68, "Parse\nConsumer", palette.yellow);
box("embed", 1890, 420, 145, 68, "Embed\nConsumer", palette.yellow);
box("index", 2080, 420, 100, 68, "Index", palette.yellow, { fontSize: 16 });
arrow("i1", 275, 454, 330, 454); arrow("i2", 540, 454, 595, 454); arrow("i3", 785, 454, 840, 454);
arrow("i4", 1100, 454, 1160, 454); arrow("i5", 1390, 454, 1450, 454); arrow("i6", 1640, 454, 1700, 454);
arrow("i7", 1845, 454, 1890, 454); arrow("i8", 2035, 454, 2080, 454);
box("dbchunks", 570, 550, 235, 62, "MySQL document_chunks\nBM25 直接读取语料", palette.cyan, { fontSize: 16 });
box("embcache", 900, 550, 235, 62, "Redis Embedding Cache\nkey = chunk_hash", palette.cyan, { fontSize: 16 });
box("milvus", 1230, 550, 235, 62, "Milvus child vectors\n+ ACL metadata", palette.cyan, { fontSize: 16 });
box("indexed", 1560, 550, 170, 62, "INDEXED\n可检索终态", palette.green, { fontSize: 16 });
note("minio-note", 1790, 535, 380, 92, "MinIO 不参加 MySQL 事务：\n先写对象 → DB 事务；DB 失败尽力补偿删除\n原件保留后可 reprocess，无需重新上传", palette.yellow);
arrow("i9", 1772, 488, 690, 550, "切片", { color: "#0891b2", strokeStyle: "dashed" });
arrow("i10", 1962, 488, 1018, 550, "embedding", { color: "#0891b2", strokeStyle: "dashed" });
arrow("i11", 2130, 488, 1348, 550, "TextNode", { color: "#0891b2", strokeStyle: "dashed" });
arrow("i12", 1465, 581, 1560, 581);

// 3. Parsing and chunking
section("parse-section", 70, 690, 2140, 355, "③ 四类文档清洗 → 统一结构树 → Heading-aware 切片", palette.cyan, "结构先行，长度限制兜底；检索 child，生成时扩展 parent");
box("txt", 105, 760, 310, 100, "TXT\nBOM / UTF-8 / GB18030\ncharset-normalizer\nNFKC · 控制符 · 保留段落", palette.cyan, { fontSize: 16 });
box("md", 450, 760, 310, 100, "Markdown\nMarkdownIt CommonMark\n去 front matter / HTML comment\n保留 heading/list/table/code", palette.cyan, { fontSize: 16 });
box("docx", 795, 760, 310, 100, "DOCX\npython-docx 按 body 顺序\nHeading / outlineLvl / list\nparagraph / table / caption", palette.cyan, { fontSize: 16 });
box("pdf", 1140, 750, 345, 120, "PDF\nDocling Layout 优先\nheading / list / table / caption\npage / bbox / 可选 OCR\npypdf layout 降级去页眉页脚", palette.cyan, { fontSize: 15 });
box("tree", 1560, 765, 250, 90, "StructuredDocument\n统一有序元素树\nheading_path · element_id\npage · bbox", palette.purple, { fontSize: 16 });
box("chunker", 1885, 750, 280, 120, "Heading-aware Parent/Child\n不跨 heading path\n表格尽量整体\nparent 1000 tokens\nchild 目标360 / hard480 / overlap60", palette.purple, { fontSize: 14 });
arrow("p1", 415, 810, 1560, 810, "统一 IR", { color: "#0891b2" });
arrow("p2", 760, 810, 1560, 810, "统一 IR", { color: "#0891b2" });
arrow("p3", 1105, 810, 1560, 810, "统一 IR", { color: "#0891b2" });
arrow("p4", 1485, 810, 1560, 810, "统一 IR", { color: "#0891b2" });
arrow("p5", 1810, 810, 1885, 810);
box("parent", 410, 925, 230, 66, "Parent chunk\nMySQL 上下文容器", palette.purple, { fontSize: 16 });
box("child", 760, 925, 230, 66, "Child chunk\nEmbedding + BM25 候选", palette.cyan, { fontSize: 16 });
box("metadata", 1110, 910, 450, 96, "Chunk Metadata\nparent_chunk_id · heading_path · element_ids/types\npage_start/end · token_count · parser · chunk_hash", palette.gray, { fontSize: 15 });
box("eval-anchor", 1690, 925, 420, 66, "评测真值锚定稳定证据定位\n而非会随切片变化的 chunk_id", palette.green, { fontSize: 16 });
arrow("p6", 2025, 870, 525, 925, "产生 parent", { color: "#7e22ce", strokeStyle: "dashed" });
arrow("p7", 2025, 870, 875, 925, "产生 child", { color: "#0891b2", strokeStyle: "dashed" });
arrow("p8", 990, 958, 1110, 958); arrow("p9", 1560, 958, 1690, 958);

// 4. Retrieval + trusted QA
section("rag", 70, 1075, 2140, 470, "④ 可信问答：3 档规则策略 + Hybrid RRF + 有界自纠错", palette.purple, "fast_faq / standard / deep_research；策略路由零额外 LLM；Query Rewrite 最多 1 次");
box("securityctx", 105, 1150, 215, 70, "JWT → SecurityContext\ntenant · user · dept · roles", palette.red, { fontSize: 16 });
box("strategy", 375, 1150, 220, 70, "3 档确定性策略\n意图 · 复杂度 · 关键词\nlatency budget", palette.blue, { fontSize: 15 });
box("intent", 650, 1150, 200, 70, "Intent Analysis\nchat / ambiguous\naction / knowledge", palette.blue, { fontSize: 15 });
box("aclset", 905, 1150, 225, 70, "① 可见文档集\nPUBLIC / dept / role / user\n异常 Fail Closed", palette.red, { fontSize: 15 });
arrow("r1", 320, 1185, 375, 1185); arrow("r2", 595, 1185, 650, 1185); arrow("r3", 850, 1185, 905, 1185);

box("dense", 1210, 1125, 215, 85, "Milvus Dense\nBGE 语义召回\nACL Metadata Filter", palette.cyan, { fontSize: 16 });
box("bm25", 1210, 1230, 215, 85, "MySQL chunks → BM25\njieba 关键词/编号\nSQL ACL corpus filter", palette.cyan, { fontSize: 15 });
box("rrf", 1495, 1175, 210, 82, "RRF 融合去重\nΣ 1 / (60 + rank)\n不相加 raw scores", palette.purple, { fontSize: 16 });
arrow("r4", 1130, 1185, 1210, 1168); arrow("r5", 1130, 1185, 1210, 1272); arrow("r6", 1425, 1168, 1495, 1210); arrow("r7", 1425, 1272, 1495, 1222);
box("rerank", 1770, 1160, 250, 110, "三级 Rerank 降级\n远程 DashScope / BGE\n→ 本地 bge-reranker-large\n→ 保留 RRF 顺序", palette.purple, { fontSize: 15 });
box("parentexpand", 2050, 1160, 130, 110, "父块扩展\n文档限额\nACL Guard", palette.red, { fontSize: 15 });
arrow("r8", 1705, 1216, 1770, 1216); arrow("r9", 2020, 1216, 2050, 1216);

box("grading", 1880, 1360, 180, 72, "Document Grading\n证据足够？", palette.yellow, { fontSize: 16 });
box("rewrite", 1530, 1360, 190, 72, "Query Rewrite\n最多 1 次", palette.yellow, { fontSize: 16 });
box("generate", 1170, 1360, 220, 72, "Answer Generation\n授权上下文 + 引用 + SSE", palette.green, { fontSize: 15 });
box("verify", 800, 1360, 220, 72, "规则验证\ngrounded · citation\nhallucination flags", palette.green, { fontSize: 15 });
box("faith", 440, 1360, 220, 72, "Faithfulness\nbasic: 确定性\nfull: LLM 检查", palette.green, { fontSize: 15 });
box("fallback", 105, 1360, 200, 72, "Safe Fallback\n无可信证据不强答", palette.red, { fontSize: 16 });
arrow("r10", 2115, 1270, 1970, 1360); arrow("r11", 1880, 1396, 1720, 1396, "不足");
arrow("r12", 1530, 1396, 1320, 1315, "回到 Retrieval", { strokeStyle: "dashed" });
arrow("r13", 1880, 1412, 1390, 1412, "通过"); arrow("r14", 1170, 1396, 1020, 1396);
arrow("r15", 800, 1396, 660, 1396); arrow("r16", 440, 1396, 305, 1396, "低分/无证据");
note("rag-note", 730, 1465, 760, 50, "关键顺序：child 精确召回 → RRF → Rerank → parent 扩展 → ACL Context Guard → LLM", palette.yellow);

// 5. Security + cache + outbox semantics
section("security", 70, 1575, 1040, 380, "⑤ 零信任 ACL 与缓存隔离", palette.red, "RBAC 控制操作；Document ACL 控制知识内容");
box("jwt", 105, 1645, 180, 62, "JWT\n你是谁", palette.red);
box("rbac", 335, 1645, 180, 62, "RBAC\n能执行什么", palette.red);
box("tenant", 565, 1645, 180, 62, "Tenant\n不能跨公司", palette.red);
box("docacl", 795, 1645, 250, 62, "Document ACL\n能读取哪些知识", palette.red);
arrow("s1", 285, 1676, 335, 1676); arrow("s2", 515, 1676, 565, 1676); arrow("s3", 745, 1676, 795, 1676);
box("acl1", 105, 1760, 250, 70, "① 计算可见集\nNone ≠ []", palette.red, { fontSize: 16 });
box("acl2", 430, 1760, 250, 70, "② 双路预过滤\nMilvus IN + BM25 SQL", palette.red, { fontSize: 16 });
box("acl3", 755, 1760, 250, 70, "③ Rerank 后 / LLM 前\n复核同一 ACL 快照", palette.red, { fontSize: 16 });
arrow("s4", 355, 1795, 430, 1795); arrow("s5", 680, 1795, 755, 1795);
note("cache-key", 105, 1870, 900, 58, "rag:cache:v3:{tenant}:{acl_fingerprint}:{corpus_version}:{strategy}:{question_hash}", palette.gray);

section("reliable", 1170, 1575, 1040, 380, "⑥ Outbox：At-least-once 下业务结果收敛", palette.orange, "不宣称跨 MySQL / RabbitMQ / MinIO / Milvus Exactly-once");
box("atomic", 1205, 1645, 230, 70, "业务数据 + 下一事件\n同一 DB 事务", palette.orange, { fontSize: 16 });
box("claim", 1490, 1645, 230, 70, "SKIP LOCKED\n多 Dispatcher 抢占", palette.orange, { fontSize: 16 });
box("confirm", 1775, 1645, 230, 70, "Persistent Publish\nPublisher Confirm", palette.orange, { fontSize: 16 });
arrow("o1", 1435, 1680, 1490, 1680); arrow("o2", 1720, 1680, 1775, 1680);
box("redeliver", 1205, 1770, 230, 70, "Commit 后 ACK 前宕机\nRabbitMQ 可能重投", palette.yellow, { fontSize: 16 });
box("eventid", 1490, 1770, 230, 70, "event_id 唯一\nprocessed_events 同事务", palette.orange, { fontSize: 16 });
box("docversion", 1775, 1770, 230, 70, "document_version\n旧事件不覆盖新状态", palette.orange, { fontSize: 16 });
arrow("o3", 1435, 1805, 1490, 1805); arrow("o4", 1720, 1805, 1775, 1805);
note("idempotent", 1205, 1880, 800, 48, "幂等副作用：chunks delete/replace · embedding chunk_hash · Milvus delete/reinsert · 有限重试 + DLQ", palette.yellow);

// 7. Governance + evaluation
section("governance", 70, 1985, 2140, 340, "⑦ 知识治理与评测闭环", palette.green, "评测的中心是判断修改是否提升、是否回归，而不是突出策略档位");
box("feedback", 105, 2060, 210, 70, "点赞 / 点踩\n答非所问快照", palette.green, { fontSize: 16 });
box("gap", 370, 2060, 220, 70, "Knowledge Gap\n租户内幂等归并", palette.green, { fontSize: 16 });
box("priority", 645, 2060, 260, 70, "优先级 Top N\n次数 × 召回失败率 × 业务权重", palette.green, { fontSize: 15 });
box("repair", 960, 2060, 230, 70, "关联修复文档版本\n等待 INDEXED", palette.green, { fontSize: 16 });
box("reverify", 1245, 2060, 220, 70, "自动回归原问题\nknowledge_gap.reverify", palette.green, { fontSize: 15 });
box("archive", 1520, 2060, 220, 70, "达标且提升超阈值\n→ ARCHIVED", palette.green, { fontSize: 16 });
arrow("g1", 315, 2095, 370, 2095); arrow("g2", 590, 2095, 645, 2095); arrow("g3", 905, 2095, 960, 2095);
arrow("g4", 1190, 2095, 1245, 2095); arrow("g5", 1465, 2095, 1520, 2095);
arrow("g6", 1630, 2130, 755, 2160, "未达标继续治理", { strokeStyle: "dashed" });

box("golden", 105, 2190, 260, 78, "Golden Dataset\n35 题 / 11 类\n33 题有文档真值", palette.purple, { fontSize: 15 });
box("run", 430, 2190, 260, 78, "真实 Engine 回放\nanswer · sources · latency\nToken · verification", palette.purple, { fontSize: 15 });
box("metrics", 755, 2180, 430, 96, "分层指标\n文档：Recall / MRR / NDCG / Precision\n证据：Evidence Recall / Coverage\n生成：Grounded / Citation / 可选 Judge\n安全与性能：ACL 泄露率 / P50 / P95", palette.purple, { fontSize: 14 });
box("compare", 1250, 2190, 250, 78, "Baseline vs Candidate\n同数据 / 代码 / 模型版本", palette.purple, { fontSize: 15 });
box("gate", 1565, 2190, 250, 78, "质量 Gate\n提升 → 发布\n退化 → 坏例分析 / 回滚", palette.green, { fontSize: 15 });
note("numbers", 1880, 2175, 290, 108, "阶段性结果（standard）\nRecall@5 0.990\nMRR@5 0.924 · NDCG@5 0.926\nP50 9.56s · P95 21.18s\n重复切片 32/35 → 0/35", palette.yellow);
arrow("g7", 365, 2229, 430, 2229); arrow("g8", 690, 2229, 755, 2229); arrow("g9", 1185, 2229, 1250, 2229); arrow("g10", 1500, 2229, 1565, 2229); arrow("g11", 1815, 2229, 1880, 2229, "报告");

// Bottom boundary notes
note("boundary", 70, 2355, 2140, 94, "当前代码事实边界：① 公开策略是 3 档；② MAX_REWRITES = 1；③ 成功态为 INDEXED；④ ACLService 仍使用 DEFAULT_TENANT_ID，且用户直授权的 user_id 传播尚需补齐；⑤ pypdf 降级不负责纯扫描 OCR；⑥ 最新评测未跑 LLM Judge，Judge 的 0 是缺测占位。", palette.red);

const scene = {
  type: "excalidraw",
  version: 2,
  source: "https://excalidraw.com",
  elements,
  appState: {
    gridSize: null,
    gridStep: 5,
    gridModeEnabled: false,
    viewBackgroundColor: "#ffffff",
    currentItemFontFamily: 2,
  },
  files: {},
};

fs.writeFileSync(output, JSON.stringify(scene, null, 2), "utf8");
console.log(`${output}\n${elements.length} elements`);
