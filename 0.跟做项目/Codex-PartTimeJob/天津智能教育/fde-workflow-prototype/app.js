const TODAY_STR = new Date().toLocaleDateString("sv-SE");
const FORBIDDEN_WORDS = ["保过", "保分", "包过", "包退", "100%上岸", "百分百上岸", "内部泄题", "绝对能考上", "必过"];

function hasRedline(text) {
  const normalized = text.normalize("NFKC").replace(/[\s\u200b]+/g, "");
  return FORBIDDEN_WORDS.some((word) => normalized.includes(word));
}

function maskedPreview(text) {
  let result = text.replace(/\b(1[3-9]\d)\d{4}(\d{4})\b/g, "$1****$2")
    .replace(/(微信号|wxid)[:：]?\s*[A-Za-z0-9_-]{4,}/gi, "$1: [WX_MASKED]");
  const names = [...appData.students.map(s => s.consult.name), ...appData.historyStudents.map(h => h.name)];
  for (const name of names.filter(n => n?.length >= 2).sort((a,b) => b.length - a.length)) {
    result = result.replaceAll(name, `学员_${name[0]}**`);
  }
  return result;
}

const INITIAL_TEACHERS = [
  {
    id: "tch-1",
    empNo: "T001",
    name: "陆明远",
    role: "学习规划",
    specialty: "C9 物理全程规划 / 择校评估",
    education: "北京大学 · 理论物理硕士",
    status: "在岗",
    avgResponse: "18m",
    historyStudents: 42,
    joinDate: "2024-03-01",
    leaveDate: "",
    note: "核心规划主管，擅长北大、南大方向全年复习节奏制定。"
  },
  {
    id: "tch-2",
    empNo: "T002",
    name: "陈致远",
    role: "学科答疑",
    specialty: "量子力学（曾谨言 / 北大真题）",
    education: "清华大学 · 物理学博士在读",
    status: "在岗",
    avgResponse: "26m",
    historyStudents: 35,
    joinDate: "2024-06-15",
    leaveDate: "",
    note: "量子力学主力答疑老师，手写推导清晰。"
  },
  {
    id: "tch-3",
    empNo: "T003",
    name: "周景澄",
    role: "学科答疑",
    specialty: "电动力学 / 电磁波与波导",
    education: "中国科学技术大学 · 物理学硕士",
    status: "在岗",
    avgResponse: "29m",
    historyStudents: 28,
    joinDate: "2024-09-01",
    leaveDate: "",
    note: "熟悉中科大 816 与电磁场边界条件专题。"
  },
  {
    id: "tch-4",
    empNo: "T004",
    name: "许清禾",
    role: "学习规划",
    specialty: "复旦 856 / 浙大择校与规划",
    education: "复旦大学 · 光学硕士",
    status: "在岗",
    avgResponse: "16m",
    historyStudents: 31,
    joinDate: "2024-08-10",
    leaveDate: "",
    note: "复旦光学方向上岸经验丰富，学员续费率高。"
  },
  {
    id: "tch-5",
    empNo: "T005",
    name: "赵衡",
    role: "学科答疑",
    specialty: "普通物理（光学 / 力学 / 电磁学）",
    education: "南京大学 · 凝聚态物理硕士",
    status: "在岗",
    avgResponse: "12m",
    historyStudents: 39,
    joinDate: "2024-05-20",
    leaveDate: "",
    note: "答疑响应速度全组第一，连续 4 周零超时。"
  },
  {
    id: "tch-6",
    empNo: "T006",
    name: "林博润",
    role: "学科答疑",
    specialty: "热力学与统计物理 / 量子力学",
    education: "浙江大学 · 物理学硕士",
    status: "在岗",
    avgResponse: "15m",
    historyStudents: 24,
    joinDate: "2025-03-01",
    leaveDate: "",
    note: "负责南大、浙大热统与量子方向答疑。"
  },
  {
    id: "tch-7",
    empNo: "T007",
    name: "顾嘉宁",
    role: "教务班主任",
    specialty: "建群交付 / 课程开通 / 物料寄送",
    education: "华东师范大学 · 物理教育本科",
    status: "离职",
    avgResponse: "22m",
    historyStudents: 64,
    joinDate: "2023-10-01",
    leaveDate: "2026-08-31",
    note: "已于 2026-08 离职读博，名下 26 届学员已全部交接给许清禾与苏念安。"
  },
  {
    id: "tch-8",
    empNo: "T008",
    name: "韩叙白",
    role: "学科答疑",
    specialty: "数学物理方法 / 理论力学",
    education: "上海交通大学 · 物理学硕士",
    status: "离职",
    avgResponse: "31m",
    historyStudents: 19,
    joinDate: "2024-04-01",
    leaveDate: "2026-06-15",
    note: "毕业入职半导体企业离职，历史答疑笔记已归档至机构知识库。"
  }
];

const INITIAL_HISTORY_STUDENTS = [
  {
    id: "his-2601",
    examYear: 2026,
    studentNo: "PF26001",
    name: "王宇",
    school: "武汉大学 · 物理学院",
    appliedSchool: "北京大学 · 物理学",
    admittedSchool: "北京大学 · 物理学",
    admittedTier: "C9",
    totalScore: 396,
    majorScore: 136,
    majorDetail: "量子 136 / 普物 132",
    outcome: "一志愿上岸",
    plannerId: "tch-1",
    tutorId: "tch-2",
    referralsBrought: 2,
    note: "26届高分上岸北大，已转介绍 27 届学员周明远（PF27001）等 2 人。"
  },
  {
    id: "his-2602",
    examYear: 2026,
    studentNo: "PF26002",
    name: "李思哲",
    school: "四川大学 · 物理学院",
    appliedSchool: "南京大学 · 物理学",
    admittedSchool: "南京大学 · 物理学",
    admittedTier: "C9",
    totalScore: 381,
    majorScore: 129,
    majorDetail: "628量子 129 / 802普物 126",
    outcome: "一志愿上岸",
    plannerId: "tch-1",
    tutorId: "tch-6",
    referralsBrought: 1,
    note: "初试复试双稳，已转介绍同校学妹江若宁（PF27003）。"
  },
  {
    id: "his-2603",
    examYear: 2026,
    studentNo: "PF26003",
    name: "张衡",
    school: "吉林大学 · 物理学院",
    appliedSchool: "复旦大学 · 物理学（856）",
    admittedSchool: "复旦大学 · 物理学（856）",
    admittedTier: "C9",
    totalScore: 378,
    majorScore: 131,
    majorDetail: "856普物 131",
    outcome: "一志愿上岸",
    plannerId: "tch-4",
    tutorId: "tch-5",
    referralsBrought: 1,
    note: "光学专题提分明显，已转介绍吴晨曦（PF27005）。"
  },
  {
    id: "his-2604",
    examYear: 2026,
    studentNo: "PF26004",
    name: "刘泽楷",
    school: "兰州大学 · 物理学院",
    appliedSchool: "中国科学技术大学 · 物理学",
    admittedSchool: "中国科学技术大学 · 物理学",
    admittedTier: "C9",
    totalScore: 369,
    majorScore: 121,
    majorDetail: "617普物 124 / 816电动力 121",
    outcome: "一志愿上岸",
    plannerId: "tch-1",
    tutorId: "tch-3",
    referralsBrought: 0,
    note: "中科大一志愿稳稳上岸。"
  },
  {
    id: "his-2605",
    examYear: 2026,
    studentNo: "PF26005",
    name: "徐嘉航",
    school: "湖南大学 · 物理学院",
    appliedSchool: "浙江大学 · 物理学",
    admittedSchool: "华东师范大学 · 物理学",
    admittedTier: "985",
    totalScore: 341,
    majorScore: 114,
    majorDetail: "720量子 114 / 826普物 118",
    outcome: "调剂上岸",
    plannerId: "tch-4",
    tutorId: "tch-6",
    referralsBrought: 0,
    note: "初试略差浙大复试线 7 分，辅导复试成功调剂华东师大 985。"
  },
  {
    id: "his-2501",
    examYear: 2025,
    studentNo: "PF25001",
    name: "陈诺",
    school: "大连理工大学 · 物理学院",
    appliedSchool: "复旦大学 · 物理学",
    admittedSchool: "复旦大学 · 物理学",
    admittedTier: "C9",
    totalScore: 384,
    majorScore: 133,
    majorDetail: "856普物 133",
    outcome: "一志愿上岸",
    plannerId: "tch-4",
    tutorId: "tch-5",
    referralsBrought: 2,
    note: "25届标杆案例，后续连续转介绍 2 位学员。"
  },
  {
    id: "his-2502",
    examYear: 2025,
    studentNo: "PF25002",
    name: "宋知远",
    school: "西安电子科技大学 · 物理学院",
    appliedSchool: "南京大学 · 物理学",
    admittedSchool: "南京大学 · 物理学",
    admittedTier: "C9",
    totalScore: 372,
    majorScore: 125,
    majorDetail: "628量子 125 / 802普物 122",
    outcome: "一志愿上岸",
    plannerId: "tch-1",
    tutorId: "tch-6",
    referralsBrought: 1,
    note: "跨方向冲刺南大凝聚态成功。"
  },
  {
    id: "his-2503",
    examYear: 2025,
    studentNo: "PF25003",
    name: "方沐阳",
    school: "苏州大学 · 物理学院",
    appliedSchool: "浙江大学 · 物理学",
    admittedSchool: "浙江大学 · 物理学",
    admittedTier: "C9",
    totalScore: 366,
    majorScore: 123,
    majorDetail: "720量子 123",
    outcome: "一志愿上岸",
    plannerId: "tch-4",
    tutorId: "tch-2",
    referralsBrought: 0,
    note: "双一流逆袭 C9 物理代表学员。"
  },
  {
    id: "his-2504",
    examYear: 2025,
    studentNo: "PF25004",
    name: "高远",
    school: "重庆大学 · 物理学院",
    appliedSchool: "北京大学 · 物理学",
    admittedSchool: "未录取（转就业）",
    admittedTier: "-",
    totalScore: 346,
    majorScore: 119,
    majorDetail: "量子 119 / 普物 116",
    outcome: "未录取",
    plannerId: "tch-1",
    tutorId: "tch-2",
    referralsBrought: 0,
    note: "英语单科略弱，考后选择进入光学研究院工作。"
  },
  {
    id: "his-2401",
    examYear: 2024,
    studentNo: "PF24001",
    name: "叶清扬",
    school: "山东大学 · 物理学院",
    appliedSchool: "中国科学技术大学 · 物理学",
    admittedSchool: "中国科学技术大学 · 物理学",
    admittedTier: "C9",
    totalScore: 379,
    majorScore: 128,
    majorDetail: "617普物 128 / 816 125",
    outcome: "一志愿上岸",
    plannerId: "tch-1",
    tutorId: "tch-3",
    referralsBrought: 2,
    note: "24届高分典范，目前在中科大攻读量子信息硕士。"
  },
  {
    id: "his-2402",
    examYear: 2024,
    studentNo: "PF24002",
    name: "苏瑾",
    school: "郑州大学 · 物理学院",
    appliedSchool: "武汉大学 · 物理学",
    admittedSchool: "武汉大学 · 物理学",
    admittedTier: "985",
    totalScore: 358,
    majorScore: 126,
    majorDetail: "653量子 126 / 868普物 124",
    outcome: "一志愿上岸",
    plannerId: "tch-7",
    tutorId: "tch-5",
    referralsBrought: 1,
    note: "双一流稳扎稳打一志愿上岸武大物理。"
  },
  {
    id: "his-2403",
    examYear: 2024,
    studentNo: "PF24003",
    name: "程逸飞",
    school: "南昌大学 · 物理与材料学院",
    appliedSchool: "南京大学 · 物理学",
    admittedSchool: "华中科技大学 · 物理学",
    admittedTier: "985",
    totalScore: 339,
    majorScore: 112,
    majorDetail: "628量子 112",
    outcome: "调剂上岸",
    plannerId: "tch-7",
    tutorId: "tch-8",
    referralsBrought: 0,
    note: "调剂阶段快速锁定华科补录名额，顺利上岸 985。"
  }
];

const INITIAL_SCHOOLS = [
  {
    id: "sch-1",
    name: "北京大学",
    college: "物理学院",
    city: "北京",
    tier: "C9 / 顶尖985",
    majorCode: "070200 物理学",
    subjects: "量子力学 + 普通物理（力热电光）",
    scoreLine26: 365,
    scoreHistory: "24年 360 / 25年 368 / 26年 365",
    ratio: "8.5 : 1",
    quota: "统招 42 人",
    difficulty: "冲刺",
    firstChoicePolicy: "保护一志愿 · 给分公允",
    books: "曾谨言《量子力学》、赵凯华《新概念物理》",
    retestWeight: "初试 60% + 复试 40%（重科研潜力与现场推导）",
    internalNote: "真题计算量较大，简并微扰与对称性分析高频出现；适合本科 985/物理强校、数学与量子基础扎实的学员冲刺。"
  },
  {
    id: "sch-2",
    name: "中国科学技术大学",
    college: "物理学院",
    city: "合肥",
    tier: "C9 / 顶尖985",
    majorCode: "070200 物理学",
    subjects: "617 普通物理A + 816 量子力学/电动力学",
    scoreLine26: 345,
    scoreHistory: "24年 335 / 25年 342 / 26年 345",
    ratio: "6.8 : 1",
    quota: "统招 68 人",
    difficulty: "冲刺",
    firstChoicePolicy: "绝对保护一志愿 · 公平透明",
    books: "张永德《量子力学》、郭硕鸿《电动力学》、程稼夫普物",
    retestWeight: "初试 50% + 复试 50%（笔试+面试）",
    internalNote: "招生体量大、对双非高分生相对友好；816 难度高且偏重物理图像与波导/微扰综合推导，需提前 8 个月系统刷真题。"
  },
  {
    id: "sch-3",
    name: "南京大学",
    college: "物理学院",
    city: "南京",
    tier: "C9 / 顶尖985",
    majorCode: "070200 物理学",
    subjects: "628 量子力学 + 802 普通物理一",
    scoreLine26: 350,
    scoreHistory: "24年 345 / 25年 352 / 26年 350",
    ratio: "6.2 : 1",
    quota: "统招 54 人",
    difficulty: "冲刺",
    firstChoicePolicy: "保护一志愿 · 不压分",
    books: "周世勋/曾谨言《量子力学》、程守洙《普通物理学》",
    retestWeight: "初试 60% + 复试 40%",
    internalNote: "凝聚态与声学国内顶尖，628 真题风格稳定、重基础概念与标准题型熟练度，性价比在 C9 物理中极高。"
  },
  {
    id: "sch-4",
    name: "复旦大学",
    college: "物理学系",
    city: "上海",
    tier: "C9 / 顶尖985",
    majorCode: "070200 物理学",
    subjects: "856 普通物理（力学/电磁学/光学/量子基础）",
    scoreLine26: 355,
    scoreHistory: "24年 350 / 25年 358 / 26年 355",
    ratio: "7.1 : 1",
    quota: "统招 38 人",
    difficulty: "冲刺",
    firstChoicePolicy: "保护一志愿 · 复试重英文文献",
    books: "赵凯华《光学》《电磁学》、贾起民《力学》",
    retestWeight: "初试 50% + 复试 50%",
    internalNote: "只考一门大综合 856，对跨考或光学/电磁学强的学生友好；但复试淘汰率略高，需提前准备专业英语与实验问答。"
  },
  {
    id: "sch-5",
    name: "浙江大学",
    college: "物理学院",
    city: "杭州",
    tier: "C9 / 顶尖985",
    majorCode: "070200 物理学",
    subjects: "720 量子力学 + 826 普通物理",
    scoreLine26: 348,
    scoreHistory: "24年 340 / 25年 350 / 26年 348",
    ratio: "6.5 : 1",
    quota: "统招 46 人",
    difficulty: "冲刺",
    firstChoicePolicy: "保护一志愿 · 题型灵活",
    books: "曾谨言《量子力学》、张三慧《大学物理学》",
    retestWeight: "初试 60% + 复试 40%",
    internalNote: "近年 720 量子力学偶尔出现开放性估算题，平时复习不能死记硬背，需结合课后习题做变式训练。"
  },
  {
    id: "sch-6",
    name: "武汉大学",
    college: "物理科学与技术学院",
    city: "武汉",
    tier: "985高校",
    majorCode: "070200 物理学",
    subjects: "653 量子力学 + 868 普通物理",
    scoreLine26: 325,
    scoreHistory: "24年 320 / 25年 328 / 26年 325",
    ratio: "4.6 : 1",
    quota: "统招 55 人",
    difficulty: "稳妥",
    firstChoicePolicy: "保护一志愿 · 扩招友好",
    books: "周世勋《量子力学教程》、程守洙《普通物理学》",
    retestWeight: "初试 60% + 复试 40%",
    internalNote: "中游 985 中性价比非常高的稳妥选择，真题重复率适中，按标准一轮+二轮真题节奏很容易拿到 125+ 专业课高分。"
  },
  {
    id: "sch-7",
    name: "华中科技大学",
    college: "物理学院",
    city: "武汉",
    tier: "985高校",
    majorCode: "070200 物理学",
    subjects: "601 数学（自命题）+ 807 量子力学/普物",
    scoreLine26: 320,
    scoreHistory: "24年 315 / 25年 322 / 26年 320",
    ratio: "4.2 : 1",
    quota: "统招 60 人",
    difficulty: "稳妥",
    firstChoicePolicy: "保护一志愿 · 给分偏宽",
    books: "周世勋《量子力学》、赵凯华《电磁学》",
    retestWeight: "初试 60% + 复试 40%",
    internalNote: "引力实验与精密测量方向实力强劲；自命题数学难度低于数一，适合高数一般但专业课扎实的学生。"
  },
  {
    id: "sch-8",
    name: "华东师范大学",
    college: "物理与电子科学学院",
    city: "上海",
    tier: "985高校",
    majorCode: "070200 物理学",
    subjects: "619 普通物理 + 817 量子力学",
    scoreLine26: 315,
    scoreHistory: "24年 310 / 25年 318 / 26年 315",
    ratio: "3.8 : 1",
    quota: "统招 48 人",
    difficulty: "保底",
    firstChoicePolicy: "保护一志愿 · 不歧视本科",
    books: "程守洙《普通物理学》、周世勋《量子力学教程》",
    retestWeight: "初试 50% + 复试 50%",
    internalNote: "光学与精密光谱全国前列，上海地区 985 里上岸门槛最友好的一档，适合求稳留沪或双非逆袭学员作为保底/目标校。"
  }
];

const INITIAL_DATA = {
  piiMasked: false,
  schools: INITIAL_SCHOOLS,
  teachers: INITIAL_TEACHERS,
  historyStudents: INITIAL_HISTORY_STUDENTS,
  rules: [
    { id: "r1", name: "学科答疑 SLA 超时阈值", desc: "专属微信群学生提问超过该时长未回复即触发告警", value: 30, unit: "分钟", enabled: true },
    { id: "r2", name: "规划与教务 SLA 超时阈值", desc: "学习规划或教务类提问超时阈值", value: 45, unit: "分钟", enabled: true },
    { id: "r3", name: "建群筹备滞留预警", desc: "处于「2 建群」环节超过该天数自动标红提醒", value: 5, unit: "天", enabled: true }
  ],
  hitlDrafts: [
    {
      id: "hitl-1",
      studentId: "stu-301",
      title: "1v1 课后学情反馈草稿 · 量子力学一轮",
      createdAt: "今天 15:40",
      status: "pending",
      content: "【本周学习反馈 · 陈思远】\n1. 本周完成表象变换与 Dirac 符号专题，核心推导准确率高。\n2. 简并微扰矩阵元化简速度仍可提升，建议先用对称性判零再计算。\n3. 下周安排：定态微扰论 + 北大近 5 年同类真题精练（每日 2.5h）。\n4. 如做题遇到卡点，随时在专属群里拍照提问，老师 30 分钟内响应。"
    },
    {
      id: "hitl-2",
      studentId: "stu-302",
      title: "阶段进度调整沟通草稿 · 电动力学",
      createdAt: "今天 14:15",
      status: "pending",
      content: "【阶段规划调整建议 · 林子轩】\n1. 近期波导与电磁波传播章节练习量略落后计划 3 天，属正常难点过渡。\n2. 已为你缩减非核心拓展题，本周集中攻克矩形波导边界条件与截止频率。\n3. 今晚答疑老师会针对 TE10 模单独发一份手写步骤拆解，先吃透这 3 道母题。"
    }
  ],
  alertLogs: [
    { time: "今天 16:50", channel: "企微 + 邮件", target: "陈致远（量子答疑）", summary: "PF27006 专属群答疑已超时 48m（阈值 30m），已升级提醒" },
    { time: "今天 16:32", channel: "企业微信", target: "陆明远（规划）", summary: "PF27003 建群筹备已进行 4 天，快递物料待签收跟进" }
  ],
  cliLogs: [
    "[16:50:12] POST /api/wechat/webhook 200 OK · group=PF27006 · SLA=48m (TIMEOUT)",
    "[16:46:05] POST /api/wechat/webhook 200 OK · group=PF27007 · intent=电动力学答疑",
    "[16:20:01] ComplianceGuard initialized · 6 forbidden keywords loaded",
    "[16:00:00] Synced 17 SOP documents from ai-edu-workflow-kb"
  ],
  students: [
    {
      id: "stu-101",
      studentNo: "PF27001",
      stage: 1,
      updatedAt: "10 分钟前",
      stageTimeline: { 1: { entered: "2026-12-10", days: 1 }, 2: null, 3: null },
      consult: {
        name: "周明远",
        school: "武汉大学 · 物理科学与技术学院（23级）",
        packageName: "27考研全程一对一VIP",
        amount: 19800,
        payStatus: "已全款",
        payDate: "2026-12-11",
        referrer: "王宇（26届上岸北大）",
        channel: "老生转介绍",
        note: "本科力学和电动力学基础较好，目标冲刺 C9 物理学，希望尽快进入择校评估。"
      },
      onboarding: {
        groupCreated: false,
        groupName: "",
        schoolSelectStatus: "未开始",
        targetSchool: "",
        schoolSelectNote: "",
        courseStatus: "待开通",
        courseDetail: "",
        expressStatus: "待寄出",
        expressTracking: "",
        expressItems: "《物理考研核心讲义》全套 + 近十年真题册"
      },
      service: {
        planner: "陆明远",
        planStatus: "待制定",
        planStage: "未启动",
        planLogs: [],
        tutor: "待分配",
        qaStatus: "未开始",
        qaPendingMinutes: 0,
        qaLogs: [],
        chatMessages: []
      }
    },
    {
      id: "stu-102",
      studentNo: "PF27002",
      stage: 1,
      updatedAt: "1 小时前",
      stageTimeline: { 1: { entered: "2026-12-07", days: 4 }, 2: null, 3: null },
      consult: {
        name: "沈佳宜",
        school: "华中科技大学 · 物理学院（23级）",
        packageName: "27考研量子+普物定向班",
        amount: 12800,
        payStatus: "已付定金",
        payDate: "2026-12-10",
        referrer: "无",
        channel: "B站",
        note: "通过B站量子力学公开课加微信，预计本周五补齐尾款后建群。"
      },
      onboarding: {
        groupCreated: false,
        groupName: "",
        schoolSelectStatus: "未开始",
        targetSchool: "",
        schoolSelectNote: "",
        courseStatus: "待开通",
        courseDetail: "",
        expressStatus: "待寄出",
        expressTracking: "",
        expressItems: "量子力学精讲讲义 + 普物真题精编"
      },
      service: {
        planner: "待分配",
        planStatus: "待制定",
        planStage: "未启动",
        planLogs: [],
        tutor: "待分配",
        qaStatus: "未开始",
        qaPendingMinutes: 0,
        qaLogs: [],
        chatMessages: []
      }
    },
    {
      id: "stu-201",
      studentNo: "PF27003",
      stage: 2,
      updatedAt: "25 分钟前",
      stageTimeline: { 1: { entered: "2026-12-05", days: 2 }, 2: { entered: "2026-12-07", days: 4 }, 3: null },
      consult: {
        name: "江若宁",
        school: "四川大学 · 物理学院（23级）",
        packageName: "27考研全程一对一VIP",
        amount: 19800,
        payStatus: "已全款",
        payDate: "2026-12-07",
        referrer: "李思哲（同校学长）",
        channel: "老生转介绍",
        note: "重点关注南大/复旦两所院校对比。"
      },
      onboarding: {
        groupCreated: true,
        groupName: "PF27003 江若宁-南大物理27",
        schoolSelectStatus: "已定校",
        targetSchool: "南京大学 · 物理学（628+802）",
        schoolSelectNote: "已完成 1v1 择校评估，确定冲南大。",
        courseStatus: "已开通",
        courseDetail: "已开通网校账号（量子+热统+普物全程班）",
        expressStatus: "已寄出",
        expressTracking: "SF148920384712",
        expressItems: "南大 628/802 专属讲义 + 历年真题套装"
      },
      service: {
        planner: "陆明远",
        planStatus: "待制定",
        planStage: "待首节规划课",
        planLogs: [{ time: "2026-12-10 19:20", text: "已预约本周六晚 20:00 开展首节全程复习规划课。" }],
        tutor: "林博润（热统/量子）",
        qaStatus: "待回复",
        qaPendingMinutes: 18,
        qaLogs: [],
        chatMessages: [
          { role: "teacher", sender: "陆明远（规划）", time: "昨天 19:20", text: "若宁你好，专属服务群已建好，纸质讲义已寄出顺丰 SF148920384712。" },
          { role: "student", sender: "江若宁", time: "今天 16:58", text: "老师好，网校已经登进去了，请问周六晚上的南大 628 规划课需要提前预习哪几章？" }
        ]
      }
    },
    {
      id: "stu-202",
      studentNo: "PF27004",
      stage: 2,
      updatedAt: "2 小时前",
      stageTimeline: { 1: { entered: "2026-12-07", days: 1 }, 2: { entered: "2026-12-08", days: 3 }, 3: null },
      consult: {
        name: "赵子涵",
        school: "山东大学 · 物理学院（23级）",
        packageName: "27考研全程一对一VIP",
        amount: 18800,
        payStatus: "已全款",
        payDate: "2026-12-08",
        referrer: "无",
        channel: "小红书",
        note: "数学基础不错，专业课希望系统补强电动力学。"
      },
      onboarding: {
        groupCreated: false,
        groupName: "待定校后建群",
        schoolSelectStatus: "择校评估中",
        targetSchool: "中科大 / 浙大（二选一）",
        schoolSelectNote: "已收集本科成绩单，等待本周四择校面谈拍板。",
        courseStatus: "已开通",
        courseDetail: "已开通先导基础课（高数物理方法 + 普物基础）",
        expressStatus: "待寄出",
        expressTracking: "",
        expressItems: "待定校后按目标院校打包寄出"
      },
      service: {
        planner: "许清禾",
        planStatus: "待制定",
        planStage: "择校中",
        planLogs: [],
        tutor: "待定校后匹配",
        qaStatus: "未开始",
        qaPendingMinutes: 0,
        qaLogs: [],
        chatMessages: []
      }
    },
    {
      id: "stu-203",
      studentNo: "PF27005",
      stage: 2,
      updatedAt: "昨天 17:40",
      stageTimeline: { 1: { entered: "2026-12-04", days: 2 }, 2: { entered: "2026-12-06", days: 5 }, 3: null },
      consult: {
        name: "吴晨曦",
        school: "吉林大学 · 物理学院（23级）",
        packageName: "27考研核心进阶班",
        amount: 15800,
        payStatus: "已全款",
        payDate: "2026-12-06",
        referrer: "张衡（26届学员）",
        channel: "微信社群",
        note: "目标复旦光学方向，时间充裕。"
      },
      onboarding: {
        groupCreated: true,
        groupName: "PF27005 吴晨曦-复旦物理27",
        schoolSelectStatus: "已定校",
        targetSchool: "复旦大学 · 物理学（856普物）",
        schoolSelectNote: "已锁定复旦 856，重点攻克光学与电磁学。",
        courseStatus: "待开通",
        courseDetail: "待教务老师审核开通 856 专属题库权限",
        expressStatus: "已签收",
        expressTracking: "SF148911223344",
        expressItems: "复旦 856 普物讲义 + 光学专题册"
      },
      service: {
        planner: "许清禾",
        planStatus: "待制定",
        planStage: "待开通课程后启动",
        planLogs: [],
        tutor: "赵衡（普物光学）",
        qaStatus: "已闭环",
        qaPendingMinutes: 0,
        qaLogs: [],
        chatMessages: [
          { role: "student", sender: "吴晨曦", time: "昨天 16:10", text: "老师，快递讲义已经签收啦，非常厚实！" },
          { role: "teacher", sender: "许清禾（规划）", time: "昨天 16:22", text: "收到就好！856 题库账号今天教务正在走开通流程，开通后发你登录指引。" }
        ]
      }
    },
    {
      id: "stu-301",
      studentNo: "PF27006",
      stage: 3,
      updatedAt: "刚刚",
      stageTimeline: { 1: { entered: "2026-11-16", days: 2 }, 2: { entered: "2026-11-18", days: 3 }, 3: { entered: "2026-11-21", days: 20 } },
      consult: {
        name: "陈思远",
        school: "北京师范大学 · 物理与天文学院（23级）",
        packageName: "27考研全程一对一VIP",
        amount: 21800,
        payStatus: "已全款",
        payDate: "2026-11-18",
        referrer: "无",
        channel: "知乎",
        note: "目标北大物理，已稳定进入一轮强化阶段。"
      },
      onboarding: {
        groupCreated: true,
        groupName: "PF27006 陈思远-北大物理27",
        schoolSelectStatus: "已定校",
        targetSchool: "北京大学 · 物理学（量子+普物）",
        schoolSelectNote: "目标北大理论物理方向。",
        courseStatus: "已开通",
        courseDetail: "全套课程 + 北大真题精讲已开通",
        expressStatus: "已签收",
        expressTracking: "SF147720193811",
        expressItems: "北大量子力学讲义 + 普物全套 + 真题卷"
      },
      service: {
        planner: "陆明远",
        planStatus: "正常推进",
        planStage: "量子力学一轮 · 微扰论与散射",
        planLogs: [
          { time: "2026-12-09 21:00", text: "完成一轮第 4 周复盘，表象变换掌握扎实，下周进入定态微扰论。" },
          { time: "2026-12-02 20:30", text: "调整每日刷题配比：量子 2.5h + 普物 1.5h。" }
        ],
        tutor: "陈致远（量子答疑）",
        qaStatus: "超时待回复",
        qaPendingMinutes: 48,
        qaLogs: [
          { time: "今天 16:28", text: "学生提问：陈老师好，请问北大 2022 真题第三题简并微扰的矩阵元怎么化简更快？" },
          { time: "昨天 19:05", text: "陈致远已回复：附手写推导过程，强调利用宇称对称性直接判零。" }
        ],
        chatMessages: [
          { role: "teacher", sender: "陈致远（量子答疑）", time: "昨天 19:05", text: "昨天那道谐振子微扰题先看宇称奇偶性，奇次幂矩阵元直接为零，省一半计算量。" },
          { role: "student", sender: "陈思远", time: "今天 16:28", text: "陈老师好，请问北大 2022 真题第三题简并微扰的矩阵元怎么化简更快？我算出来非对角元消不掉。" },
          { role: "system", sender: "SLA 监控", time: "今天 16:58", text: "已超过答疑 SLA 阈值（30 分钟），已向陈致远下发企微 + 邮件提醒。" }
        ]
      }
    },
    {
      id: "stu-302",
      studentNo: "PF27007",
      stage: 3,
      updatedAt: "18 分钟前",
      stageTimeline: { 1: { entered: "2026-11-09", days: 1 }, 2: { entered: "2026-11-10", days: 4 }, 3: { entered: "2026-11-14", days: 27 } },
      consult: {
        name: "林子轩",
        school: "电子科技大学 · 物理学院（23级）",
        packageName: "27考研全程一对一VIP",
        amount: 19800,
        payStatus: "已全款",
        payDate: "2026-11-10",
        referrer: "周明（线下宣讲推荐）",
        channel: "线下宣讲",
        note: "电动力学较薄弱，需要高频督学与答疑跟进。"
      },
      onboarding: {
        groupCreated: true,
        groupName: "PF27007 林子轩-中科大物理27",
        schoolSelectStatus: "已定校",
        targetSchool: "中国科学技术大学 · 物理学（617+816）",
        schoolSelectNote: "已定中科大普通物理 + 量子力学/电动力学。",
        courseStatus: "已开通",
        courseDetail: "全套课程 + 电动力学专项训练已开通",
        expressStatus: "已签收",
        expressTracking: "SF146609812345",
        expressItems: "中科大真题全解 + 电动力学专题讲义"
      },
      service: {
        planner: "陆明远",
        planStatus: "需调整",
        planStage: "电动力学 · 电磁波传播与波导",
        planLogs: [
          { time: "2026-12-08 18:10", text: "近期波导章节进度落后 3 天，已缩减非核心习题，聚焦高频考点。" }
        ],
        tutor: "周景澄（电动力答疑）",
        qaStatus: "超时待回复",
        qaPendingMinutes: 37,
        qaLogs: [
          { time: "今天 16:39", text: "学生提问：周老师，矩形波导 TE10 模的截止频率边界条件推导卡住了，有点跟不上节奏。" }
        ],
        chatMessages: [
          { role: "student", sender: "林子轩", time: "今天 16:39", text: "周老师，矩形波导 TE10 模的截止频率边界条件推导卡住了，这章感觉有点跟不上节奏。" },
          { role: "system", sender: "SLA 监控", time: "今天 17:09", text: "已超过答疑 SLA 阈值（30 分钟），检测到负向情绪关键词「跟不上」，建议优先介入。" }
        ]
      }
    },
    {
      id: "stu-303",
      studentNo: "PF27008",
      stage: 3,
      updatedAt: "3 小时前",
      stageTimeline: { 1: { entered: "2026-11-20", days: 2 }, 2: { entered: "2026-11-22", days: 2 }, 3: { entered: "2026-11-24", days: 17 } },
      consult: {
        name: "张景行",
        school: "南开大学 · 物理科学学院（23级）",
        packageName: "27考研全程一对一VIP",
        amount: 19800,
        payStatus: "已全款",
        payDate: "2026-11-22",
        referrer: "无",
        channel: "B站",
        note: "自律性强，每周固定周日晚上做阶段复盘。"
      },
      onboarding: {
        groupCreated: true,
        groupName: "PF27008 张景行-复旦物理27",
        schoolSelectStatus: "已定校",
        targetSchool: "复旦大学 · 物理学（856普物）",
        schoolSelectNote: "已定复旦 856 方向。",
        courseStatus: "已开通",
        courseDetail: "全套课程 + 光学实验专题已开通",
        expressStatus: "已签收",
        expressTracking: "SF146888991122",
        expressItems: "复旦 856 讲义 + 历年真题"
      },
      service: {
        planner: "许清禾",
        planStatus: "正常推进",
        planStage: "普通物理一轮 · 波动光学",
        planLogs: [
          { time: "2026-12-10 21:30", text: "干涉与衍射章节测试 88 分，节奏稳定，按计划推进偏振光学。" }
        ],
        tutor: "赵衡（普物答疑）",
        qaStatus: "已闭环",
        qaPendingMinutes: 0,
        qaLogs: [
          { time: "今天 13:40", text: "赵衡已回复：夫琅禾费单缝衍射半波带法图解已发群，学生确认已理解。" }
        ],
        chatMessages: [
          { role: "student", sender: "张景行", time: "今天 13:26", text: "赵老师，夫琅禾费单缝衍射的半波带法和积分法在暗纹条件上怎么对应记忆？" },
          { role: "teacher", sender: "赵衡（普物答疑）", time: "今天 13:40", text: "记住核心：偶数个半波带两两相消即暗纹（a sinθ = kλ），积分法 sin(u)/u=0 给出的 u=kπ 完全等价。" },
          { role: "student", sender: "张景行", time: "今天 13:44", text: "明白了，谢谢赵老师！" }
        ]
      }
    }
  ]
};

const STAGES = [
  { id: 1, name: "咨询缴费", sub: "学校 · 姓名 · 缴费 · 渠道 · 介绍人" },
  { id: 2, name: "建群", sub: "择校 · 课程开通 · 快递物料" },
  { id: 3, name: "服务", sub: "学习规划 · 答疑" }
];

const CHANNELS = ["老生转介绍", "B站", "小红书", "知乎", "微信社群", "线下宣讲", "其他"];

const VIEW_META = {
  overview: { title: "总览驾驶舱", sub: "以学生（学号）为最小业务单元 · 咨询缴费 → 建群 → 服务全周期监控" },
  board: { title: "学生业务看板", sub: "三环节推进视图 · 点击任意学生右侧展开完整三环节档案" },
  wechat: { title: "微信群监控面板", sub: "1 学生 = 1 专属群 · 聊天记录 AI 总结与手动提醒企微老师答疑（不在平台直接回复）" },
  "students-db": { title: "学生数据库（历年考研成果）", sub: "与在读业务流解耦 · 专注统计历年上岸率、一志愿录取、均分与口碑转介绍" },
  "teachers-db": { title: "教师数据库", sub: "师资花名册管理 · 包含在岗 / 离职状态、擅长科目与当前带生负荷" },
  schools: { title: "择校数据库", sub: "物理考研院校报录比、考试科目、复试线与内部择校评估库" },
  alerts: { title: "超时规则与告警中心", sub: "HITL 人工复核队列、SLA 阈值配置与企微催办日志" },
  cli: { title: "WeChat CLI 与本地节点", sub: "Webhook 事件测试台、本地私有节点状态与 SOP 知识库同步" }
};

let appData = loadData();
let ui = {
  nav: "overview", // overview | board | wechat | students-db | teachers-db | schools | alerts | cli
  boardView: "board", // board | list
  search: "",
  channel: "all",
  studentDbYear: "all", // all | 2026 | 2025 | 2024
  studentDbSearch: "",
  studentDbOutcome: "all",
  studentDbTeacherId: "all",
  teacherStatus: "all", // all | 在岗 | 离职
  teacherRole: "all",
  teacherSearch: "",
  schoolSearch: "",
  schoolTier: "all",
  schoolDifficulty: "all",
  wechatFilter: "all", // all | timeout | pending | closed
  activeChatStudentId: "stu-301",
  selectedStudentId: null,
  selectedHistoryId: null,
  selectedTeacherId: null,
  selectedSchoolId: null,
  drawerMode: "view" // view | create | history-view | teacher-view | teacher-create | school-view | school-create
};

let _saveQueue = Promise.resolve();
let _backendOnline = false;

function loadData() {
  return JSON.parse(JSON.stringify(INITIAL_DATA));
}

function saveData() {
  const body = JSON.stringify(appData);
  _saveQueue = _saveQueue
    .then(() =>
      fetch("/api/state", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body
      })
    )
    .then((res) => {
      if (!res.ok) throw new Error();
      _backendOnline = true;
      return true;
    })
    .catch(() => {
      _backendOnline = false;
      showToast("保存失败，请刷新核对数据");
      return false;
    });
  return _saveQueue;
}

async function postAction(path, payload, button) {
  if (button.disabled) return false;
  button.disabled = true;
  try {
    if (await _saveQueue === false) return false;
    const res = await fetch(path, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!res.ok || !data.state) {
      showToast(data.detail?.message || (typeof data.detail === "string" ? data.detail : "操作未完成，请刷新核对"));
      return false;
    }
    appData = data.state;
    return true;
  } catch (e) {
    showToast("未收到服务端确认，请刷新核对");
    return false;
  } finally {
    button.disabled = false;
  }
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function displayName(name) {
  if (!appData.piiMasked || !name) return name;
  return name.slice(0, 1) + "**";
}

function formatMoney(val) {
  return "¥" + (Number(val) || 0).toLocaleString("zh-CN");
}

function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.remove("show"), 2300);
}

function validateRequiredFields(fieldDefs) {
  let valid = true;
  fieldDefs.forEach(({ id, msg }) => {
    const inp = document.getElementById(id);
    if (!inp) return;
    const wrapper = inp.closest(".field");
    if (!wrapper) return;
    const oldErr = wrapper.querySelector(".field-error");
    if (oldErr) oldErr.remove();
    wrapper.classList.remove("has-error");
    if (!inp.value.trim()) {
      valid = false;
      wrapper.classList.add("has-error");
      const errEl = document.createElement("span");
      errEl.className = "field-error";
      errEl.textContent = msg;
      wrapper.appendChild(errEl);
      inp.addEventListener(
        "input",
        () => {
          wrapper.classList.remove("has-error");
          const e = wrapper.querySelector(".field-error");
          if (e) e.remove();
        },
        { once: true }
      );
    }
  });
  return valid;
}

function getManagedGroups() {
  return appData.students.filter((s) => s.onboarding.groupCreated);
}

function getTimeoutGroups() {
  const threshold = (appData.rules.find((r) => r.id === "r1") || { value: 30 }).value;
  return getManagedGroups().filter(
    (s) => s.service.qaStatus === "超时待回复" || (s.service.qaStatus === "待回复" && s.service.qaPendingMinutes >= threshold)
  );
}

function getOnboardingDoneCount(s) {
  let done = 0;
  if (s.onboarding.schoolSelectStatus === "已定校") done++;
  if (s.onboarding.courseStatus === "已开通") done++;
  if (s.onboarding.expressStatus === "已寄出" || s.onboarding.expressStatus === "已签收") done++;
  return done;
}

function getStageDays(s, stageId) {
  const entry = s.stageTimeline && s.stageTimeline[stageId];
  if (!entry) return null;
  if (s.stage === stageId && entry.entered) {
    const elapsed = (Date.parse(TODAY_STR) - Date.parse(entry.entered)) / 86400000;
    if (Number.isFinite(elapsed)) return Math.max(0, Math.floor(elapsed));
  }
  return entry.days || 0;
}

function getStageDurationText(s, stageId) {
  const entry = s.stageTimeline && s.stageTimeline[stageId];
  if (!entry) return "未进入";
  const d = getStageDays(s, stageId);
  if (s.stage > stageId) return `已完成 · 耗时 ${d} 天`;
  if (s.stage === stageId) return d === 0 ? "今天进入（0 天）" : `已进行 ${d} 天（${entry.entered} 进入）`;
  return "未进入";
}

function getStepShortDays(s, stageId) {
  const entry = s.stageTimeline && s.stageTimeline[stageId];
  if (!entry) return "未进入";
  const d = getStageDays(s, stageId);
  if (s.stage > stageId) return `耗时 ${d} 天`;
  if (s.stage === stageId) return d === 0 ? "今日进入" : `已 ${d} 天`;
  return "未进入";
}

function renderDaysChip(s, stageId) {
  const d = getStageDays(s, stageId);
  if (d === null) return "";
  const buildThreshold = (appData.rules.find((r) => r.id === "r3") || { value: 5 }).value;
  let cls = "";
  if (stageId === 1 && d >= 3) cls = "slow";
  if (stageId === 2 && d >= buildThreshold) cls = "overdue";
  else if (stageId === 2 && d >= 3) cls = "slow";
  const label = d === 0 ? "今日进入" : `已 ${d} 天`;
  return `<span class="days-chip ${cls}">
    <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"></circle><polyline points="12 7 12 12 15 14"></polyline></svg>
    ${label}
  </span>`;
}

function checkIconSvg(done) {
  if (done) {
    return `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>`;
  }
  return `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="8"></circle></svg>`;
}

function uniqueStudentNo(id, current) {
  const input = document.getElementById(id);
  const no = input.value.trim().toUpperCase();
  const duplicate = [...appData.students, ...appData.historyStudents]
    .some(s => s !== current && s.studentNo.toUpperCase() === no);
  input.setCustomValidity(duplicate ? "学号已存在，请核对在读及历年学生" : "");
  input.value = no;
  return input.reportValidity();
}

function generateNextStudentNo() {
  let maxNum = 27000;
  [...appData.students, ...appData.historyStudents].forEach((s) => {
    const m = String(s.studentNo || "").match(/^PF(27\d+)$/);
    if (m) {
      const n = parseInt(m[1], 10);
      if (n > maxNum) maxNum = n;
    }
  });
  return "PF" + String(maxNum + 1);
}

/* ---------- Shell & Nav Rendering ---------- */

function syncChrome() {
  const meta = VIEW_META[ui.nav];
  document.getElementById("pageTitle").textContent = meta.title;
  document.getElementById("pageSubtitle").textContent = meta.sub;

  document.querySelectorAll("#sidebarNav .nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.nav === ui.nav);
  });

  document.getElementById("navStudentCount").textContent = appData.students.length;
  const allStuEl = document.getElementById("navAllStudentCount");
  if (allStuEl) allStuEl.textContent = (appData.historyStudents || []).length;
  const tchEl = document.getElementById("navTeacherCount");
  if (tchEl) tchEl.textContent = (appData.teachers || []).length;
  const schoolCountEl = document.getElementById("navSchoolCount");
  if (schoolCountEl) schoolCountEl.textContent = (appData.schools || []).length;
  const timeouts = getTimeoutGroups().length;
  const timeoutBadge = document.getElementById("navTimeoutCount");
  timeoutBadge.textContent = timeouts;
  timeoutBadge.style.display = timeouts > 0 ? "" : "none";

  const pendingHitl = appData.hitlDrafts.filter((d) => d.status === "pending").length;
  const hitlBadge = document.getElementById("navHitlCount");
  hitlBadge.textContent = pendingHitl;
  hitlBadge.style.display = pendingHitl > 0 ? "" : "none";

  const piiBtn = document.getElementById("btnPiiToggle");
  piiBtn.classList.toggle("active-toggle", appData.piiMasked);
  document.getElementById("piiLabel").textContent = appData.piiMasked ? "PII 脱敏：开" : "PII 脱敏：关";

  const addStuBtn = document.getElementById("btnAddStudent");
  const viewHasOwnPrimary = ["wechat", "students-db", "teachers-db", "schools", "cli"].includes(ui.nav);
  addStuBtn.classList.toggle("btn-primary", !viewHasOwnPrimary);
  addStuBtn.classList.toggle("btn-secondary", viewHasOwnPrimary);
}

function renderApp() {
  syncChrome();
  const root = document.getElementById("viewRoot");
  if (ui.nav === "overview") renderOverview(root);
  else if (ui.nav === "board") renderBoardModule(root);
  else if (ui.nav === "wechat") renderWechatModule(root);
  else if (ui.nav === "students-db") renderStudentsDbModule(root);
  else if (ui.nav === "teachers-db") renderTeachersDbModule(root);
  else if (ui.nav === "schools") renderSchoolsModule(root);
  else if (ui.nav === "alerts") renderAlertsModule(root);
  else if (ui.nav === "cli") renderCliModule(root);
}

/* ---------- VIEW 1: OVERVIEW ---------- */

function renderOverview(root) {
  const total = appData.students.length;
  const groups = getManagedGroups();
  const timeouts = getTimeoutGroups();
  const pendingHitl = appData.hitlDrafts.filter((d) => d.status === "pending").length;
  const c1 = appData.students.filter((s) => s.stage === 1).length;
  const c2 = appData.students.filter((s) => s.stage === 2).length;
  const c3 = appData.students.filter((s) => s.stage === 3).length;

  const avgDays = (stageId) => {
    const arr = appData.students.filter((s) => s.stage === stageId);
    if (!arr.length) return "0";
    const sum = arr.reduce((acc, s) => acc + (getStageDays(s, stageId) || 0), 0);
    return (sum / arr.length).toFixed(1);
  };

  // SLA Gauge math (semi-circle radius 56, arc length = PI * 56 ≈ 175.9)
  const closedOrWait = groups.length - timeouts.length;
  const slaRate = groups.length ? Math.round((closedOrWait / groups.length) * 100) : 100;
  const arcLen = 175.9;
  const dashOffset = (arcLen * (1 - slaRate / 100)).toFixed(1);
  const gaugeColor = slaRate >= 80 ? "#059669" : slaRate >= 60 ? "#d97706" : "#dc2626";

  // Yearly admission trend (dynamic latest 3 years)
  const hist = appData.historyStudents || [];
  const allYears = Array.from(new Set(hist.map((h) => Number(h.examYear)))).sort((a, b) => a - b);
  const trendYears = allYears.slice(-3);
  const years = trendYears.map((y) => {
    const st = calcOutcomeStats(hist.filter((h) => Number(h.examYear) === y));
    return { year: y, rate: st.rate, avgTotal: st.avgTotal, total: st.total };
  });

  const queueGroups = [...groups].sort((a, b) => b.service.qaPendingMinutes - a.service.qaPendingMinutes);

  const activeTeachers = (appData.teachers || []).filter((t) => t.status === "在岗");
  const responseTime = t => t.weeklyResponse ?? (parseFloat(t.avgResponse) || Infinity);

  root.innerHTML = `
    <div class="metrics-strip">
      <div class="metric-box">
        <div class="metric-label">在册学生 / 已建专属群</div>
        <div class="metric-value">${total} <span style="font-size:15px;font-weight:500;color:var(--text-muted)">/ ${groups.length} 群</span></div>
        <div class="metric-foot">1 咨询缴费 ${c1} · 2 建群 ${c2} · 3 服务 ${c3}</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">当前超时未回复群</div>
        <div class="metric-value ${timeouts.length > 0 ? "danger" : ""}">${timeouts.length}</div>
        <div class="metric-foot">答疑阈值 ${(appData.rules[0] || { value: 30 }).value} 分钟 · 需企微提醒</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">历年综合上岸率</div>
        <div class="metric-value">${calcOutcomeStats(hist).rate}%</div>
        <div class="metric-foot">全部年份共 ${hist.length} 人 · 均分 ${calcOutcomeStats(hist).avgTotal}</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">HITL 待人工复核草稿</div>
        <div class="metric-value">${pendingHitl}</div>
        <div class="metric-foot">本月 AI 提效估算节约 ¥2,473</div>
      </div>
    </div>

    <div class="charts-grid">
      <!-- Visual 1: SLA Gauge -->
      <section class="chart-card">
        <div class="chart-head">
          <h2 class="chart-title">微信群 SLA 按时响应仪表</h2>
          <span class="chart-sub tabular">纳管 ${groups.length} 群</span>
        </div>
        <div class="gauge-wrap">
          <svg width="160" height="92" viewBox="0 0 160 92" aria-label="SLA 按时响应率 ${slaRate}%">
            <path d="M 24 80 A 56 56 0 0 1 136 80" fill="none" stroke="#e5e7eb" stroke-width="12" stroke-linecap="round"></path>
            <path d="M 24 80 A 56 56 0 0 1 136 80" fill="none" stroke="${gaugeColor}" stroke-width="12" stroke-linecap="round" stroke-dasharray="${arcLen}" stroke-dashoffset="${dashOffset}"></path>
            <text x="80" y="66" text-anchor="middle" font-size="24" font-weight="700" fill="#111827" class="tabular">${slaRate}%</text>
            <text x="80" y="84" text-anchor="middle" font-size="11" fill="#6b7280">未超时占比</text>
          </svg>
          <div class="gauge-legend">
            <span>正常 ${closedOrWait} 群</span>
            <span style="color:${timeouts.length > 0 ? "var(--danger)" : "var(--text-muted)"}">已超时 ${timeouts.length} 群</span>
          </div>
        </div>
      </section>

      <!-- Visual 2: 3-Stage Distribution Bars -->
      <section class="chart-card clickable" style="cursor:pointer" id="chartJumpBoard" tabindex="0">
        <div class="chart-head">
          <h2 class="chart-title">27 届三环节分布与平均停留</h2>
          <span class="chart-sub">共 ${total} 人 →</span>
        </div>
        <div class="bar-list">
          <div>
            <div class="bar-item-head">
              <span>1 咨询缴费</span>
              <span class="tabular" style="color:var(--text-secondary)"><strong>${c1}</strong> 人 · 均 ${avgDays(1)} 天</span>
            </div>
            <div class="bar-track"><div class="bar-fill" style="width:${total ? Math.round((c1 / total) * 100) : 0}%;background:#0f4c81"></div></div>
          </div>
          <div>
            <div class="bar-item-head">
              <span>2 建群</span>
              <span class="tabular" style="color:var(--text-secondary)"><strong>${c2}</strong> 人 · 均 ${avgDays(2)} 天</span>
            </div>
            <div class="bar-track"><div class="bar-fill" style="width:${total ? Math.round((c2 / total) * 100) : 0}%;background:#d97706"></div></div>
          </div>
          <div>
            <div class="bar-item-head">
              <span>3 服务</span>
              <span class="tabular" style="color:var(--text-secondary)"><strong>${c3}</strong> 人 · 均 ${avgDays(3)} 天</span>
            </div>
            <div class="bar-track"><div class="bar-fill" style="width:${total ? Math.round((c3 / total) * 100) : 0}%;background:#059669"></div></div>
          </div>
        </div>
      </section>

      <!-- Visual 3: Yearly Admission Rate Trend -->
      <section class="chart-card clickable" style="cursor:pointer" id="chartJumpStudentsDb" tabindex="0">
        <div class="chart-head">
          <h2 class="chart-title">历年考研上岸率趋势</h2>
          <span class="chart-sub">${trendYears.join(" / ")} 届 →</span>
        </div>
        <div class="col-bars">
          ${years
            .map(
              (y) => `
            <div class="col-bar-item">
              <div class="col-bar-val">${y.rate}%</div>
              <div class="col-bar-track">
                <div class="col-bar-fill" style="height:${y.rate}%;background:${y.rate >= 90 ? "#059669" : "#0f4c81"}"></div>
              </div>
              <div class="col-bar-label">${y.year}届</div>
            </div>`
            )
            .join("")}
        </div>
      </section>
    </div>

    <div class="overview-grid">
      <section class="panel">
        <div class="panel-head">
          <div>
            <h2 class="panel-title">专属微信群实时监控队列</h2>
            <span class="panel-sub">按学号 + 学生姓名展示 · 点击可查看档案或进入群聊总结与提醒</span>
          </div>
          <button type="button" class="btn btn-secondary btn-sm" id="btnGoWechat">进入微信群监控 →</button>
        </div>
        <table class="simple-table">
          <thead>
            <tr>
              <th>学号 / 学生姓名</th>
              <th>责任老师</th>
              <th>未回复</th>
              <th>状态</th>
              <th>操作</th>
            </tr>
          </thead>
          <tbody>
            ${queueGroups
              .map((s) => {
                const isOver = s.service.qaStatus === "超时待回复";
                const isWait = s.service.qaStatus === "待回复";
                const tagCls = isOver ? "danger" : isWait ? "warn" : "ok";
                const timerTxt = s.service.qaPendingMinutes > 0 ? `${s.service.qaPendingMinutes}m` : "-";
                return `
                  <tr data-open-student="${s.id}">
                    <td class="nowrap">
                      <span class="student-no" style="margin-right:8px">${escapeHtml(s.studentNo)}</span>
                      <span style="font-weight:600;color:var(--text-primary)">${escapeHtml(displayName(s.consult.name))}</span>
                    </td>
                    <td class="nowrap">${escapeHtml(s.service.tutor)}</td>
                    <td class="tabular nowrap" style="font-weight:600;color:${isOver ? "var(--danger)" : "var(--text-primary)"}">${timerTxt}</td>
                    <td class="nowrap"><span class="status-tag ${tagCls}"><span class="status-dot"></span>${escapeHtml(s.service.qaStatus)}</span></td>
                    <td class="nowrap">
                      <button type="button" class="btn btn-secondary btn-sm" data-open-chat="${s.id}">查看总结 / 提醒</button>
                    </td>
                  </tr>
                `;
              })
              .join("")}
          </tbody>
        </table>
      </section>

      <section class="panel">
        <div class="panel-head">
          <div>
            <h2 class="panel-title">在岗教师响应时间排行</h2>
            <span class="panel-sub">近 7 天首次响应 · 无样本时显示档案参考值</span>
          </div>
          <button type="button" class="btn btn-secondary btn-sm" id="btnGoTeachers">教师库 →</button>
        </div>
        <div class="panel-body">
          ${[...activeTeachers]
            .sort((a, b) => responseTime(a) - responseTime(b))
            .map((t) => {
              const mins = responseTime(t);
              const curStu = getActiveStudentsForTeacher(t.name);
              const overCount = curStu.filter((s) => s.service.qaStatus === "超时待回复").length;
              const valColor = overCount > 0 ? "var(--danger)" : mins >= 25 ? "var(--warning)" : "var(--success)";
              const subTxt = overCount > 0 ? `当前 ${overCount} 群超时` : `在带 ${curStu.length} 群 · 响应正常`;
              return `
                <div class="teacher-row" style="cursor:pointer" data-open-teacher="${t.id}">
                  <div>
                    <div class="teacher-name">${escapeHtml(t.name)} <span class="student-no">${escapeHtml(t.empNo)}</span></div>
                    <div class="teacher-role">${escapeHtml(t.role)} · ${escapeHtml(t.specialty.split(/[\/（]/)[0].trim())}</div>
                  </div>
                  <div class="teacher-stat">
                    <div style="font-weight:700;font-size:14px;color:${valColor}">${Number.isFinite(mins) ? `${t.weeklyResponse == null ? "参考" : "均响"} ${mins} 分钟` : "暂无样本"}</div>
                    <div style="font-size:12px;color:${overCount > 0 ? "var(--danger)" : "var(--text-muted)"}">${subTxt}</div>
                  </div>
                </div>`;
            })
            .join("")}
        </div>
      </section>
    </div>
  `;

  document.getElementById("chartJumpBoard").addEventListener("click", () => {
    ui.nav = "board";
    renderApp();
  });

  document.getElementById("chartJumpStudentsDb").addEventListener("click", () => {
    ui.nav = "students-db";
    renderApp();
  });

  document.getElementById("btnGoWechat").addEventListener("click", () => {
    ui.nav = "wechat";
    renderApp();
  });

  document.getElementById("btnGoTeachers").addEventListener("click", () => {
    ui.nav = "teachers-db";
    renderApp();
  });

  root.querySelectorAll("[data-open-chat]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      ui.activeChatStudentId = btn.dataset.openChat;
      ui.nav = "wechat";
      renderApp();
    });
  });

  root.querySelectorAll("[data-open-student]").forEach((tr) => {
    tr.addEventListener("click", () => openProfileDrawer(tr.dataset.openStudent));
  });

  root.querySelectorAll("[data-open-teacher]").forEach((el) => {
    el.addEventListener("click", () => openTeacherDrawer(el.dataset.openTeacher));
  });
}

/* ---------- VIEW 2: 3-STAGE STUDENT BOARD ---------- */

function getFilteredStudents() {
  const q = ui.search.trim().toLowerCase();
  return appData.students.filter((s) => {
    if (ui.channel !== "all" && s.consult.channel !== ui.channel) return false;
    if (!q) return true;
    const hay = [
      s.studentNo,
      s.consult.name,
      s.consult.school,
      s.consult.referrer,
      s.consult.channel,
      s.consult.packageName,
      s.onboarding.targetSchool,
      s.service.planner,
      s.service.tutor
    ]
      .join(" ")
      .toLowerCase();
    return hay.includes(q);
  });
}

function renderCardStage1(s) {
  const isPaid = s.consult.payStatus === "已全款";
  return `
    <div class="card-top">
      <div class="student-ident">
        <div class="student-name-row">
          <span class="student-name">${escapeHtml(displayName(s.consult.name))}</span>
          <span class="student-no">${escapeHtml(s.studentNo)}</span>
        </div>
        <div class="student-school">${escapeHtml(s.consult.school)}</div>
      </div>
      <span class="status-tag ${isPaid ? "ok" : "warn"}"><span class="status-dot"></span>${escapeHtml(s.consult.payStatus)}</span>
    </div>
    <div class="card-meta-grid">
      <div class="meta-cell">
        <div class="meta-label">缴费金额 / 班型</div>
        <div class="meta-val tabular">${formatMoney(s.consult.amount)} · ${escapeHtml(s.consult.packageName)}</div>
      </div>
      <div class="meta-cell">
        <div class="meta-label">来源渠道</div>
        <div class="meta-val">${escapeHtml(s.consult.channel)}</div>
      </div>
      <div class="meta-cell">
        <div class="meta-label">介绍人</div>
        <div class="meta-val">${escapeHtml(s.consult.referrer || "无")}</div>
      </div>
      <div class="meta-cell">
        <div class="meta-label">缴费日期</div>
        <div class="meta-val tabular">${escapeHtml(s.consult.payDate || "-")}</div>
      </div>
    </div>
    <div class="card-foot">
      <span>${renderDaysChip(s, 1)} · 更新于 ${escapeHtml(s.updatedAt)}</span>
      <span class="card-link-hint">查看学生档案 →</span>
    </div>
  `;
}

function renderCardStage2(s) {
  const ob = s.onboarding;
  const doneCount = getOnboardingDoneCount(s);
  const schoolDone = ob.schoolSelectStatus === "已定校";
  const courseDone = ob.courseStatus === "已开通";
  const expressDone = ob.expressStatus === "已寄出" || ob.expressStatus === "已签收";
  return `
    <div class="card-top">
      <div class="student-ident">
        <div class="student-name-row">
          <span class="student-name">${escapeHtml(displayName(s.consult.name))}</span>
          <span class="student-no">${escapeHtml(s.studentNo)}</span>
        </div>
        <div class="student-school">${escapeHtml(ob.targetSchool || s.consult.school)}</div>
      </div>
      <span class="status-tag ${doneCount === 3 ? "ok" : "warn"} tabular">${doneCount}/3 项完成</span>
    </div>
    <div class="check-strip">
      <div class="check-item ${schoolDone ? "done" : ""}">
        <div class="check-item-head">${checkIconSvg(schoolDone)} 择校</div>
        <div class="check-item-sub">${escapeHtml(ob.schoolSelectStatus)}</div>
      </div>
      <div class="check-item ${courseDone ? "done" : ""}">
        <div class="check-item-head">${checkIconSvg(courseDone)} 课程开通</div>
        <div class="check-item-sub">${escapeHtml(ob.courseStatus)}</div>
      </div>
      <div class="check-item ${expressDone ? "done" : ""}">
        <div class="check-item-head">${checkIconSvg(expressDone)} 快递物料</div>
        <div class="check-item-sub">${escapeHtml(ob.expressStatus)}</div>
      </div>
    </div>
    <div class="card-foot">
      <span>${renderDaysChip(s, 2)} · ${ob.groupCreated ? "专属群已建" : "待建专属群"}</span>
      <span class="card-link-hint">查看学生档案 →</span>
    </div>
  `;
}

function renderCardStage3(s) {
  const sv = s.service;
  let badgeClass = "ok";
  let badgeText = "服务正常";
  if (sv.qaStatus === "超时待回复") {
    badgeClass = "danger";
    badgeText = `答疑超时 ${sv.qaPendingMinutes}m`;
  } else if (sv.qaStatus === "待回复") {
    badgeClass = "warn";
    badgeText = `待答疑 ${sv.qaPendingMinutes}m`;
  } else if (sv.planStatus === "需调整") {
    badgeClass = "warn";
    badgeText = "规划需调整";
  }

  return `
    <div class="card-top">
      <div class="student-ident">
        <div class="student-name-row">
          <span class="student-name">${escapeHtml(displayName(s.consult.name))}</span>
          <span class="student-no">${escapeHtml(s.studentNo)}</span>
        </div>
        <div class="student-school">${escapeHtml(s.onboarding.targetSchool || s.consult.school)}</div>
      </div>
      <span class="status-tag ${badgeClass} tabular"><span class="status-dot"></span>${escapeHtml(badgeText)}</span>
    </div>
    <div class="service-rows">
      <div class="service-line">
        <span class="service-key">学习规划</span>
        <span class="service-val">${escapeHtml(sv.planStage)}（${escapeHtml(sv.planStatus)}）</span>
      </div>
      <div class="service-line">
        <span class="service-key">答疑服务</span>
        <span class="service-val ${sv.qaStatus === "超时待回复" ? "urgent" : ""}">${escapeHtml(sv.tutor)} · ${escapeHtml(sv.qaStatus)}</span>
      </div>
    </div>
    <div class="card-foot">
      <span>${renderDaysChip(s, 3)} · 规划：${escapeHtml(sv.planner)}</span>
      <span class="card-link-hint">查看学生档案 →</span>
    </div>
  `;
}

function renderBoardResultsHtml(list) {
  if (ui.boardView === "board") {
    return `<div class="kanban-grid">${STAGES.map((stage) => {
      const items = list.filter((s) => s.stage === stage.id);
      const cards =
        items.length === 0
          ? `<div class="empty-col">暂无处于「${stage.name}」的学生</div>`
          : items
              .map((s) => {
                const sel = s.id === ui.selectedStudentId && ui.drawerMode === "view" ? "selected" : "";
                const inner =
                  stage.id === 1 ? renderCardStage1(s) : stage.id === 2 ? renderCardStage2(s) : renderCardStage3(s);
                return `<article class="student-card ${sel}" data-student-id="${s.id}" tabindex="0" role="button">${inner}</article>`;
              })
              .join("");
      return `
        <section class="kanban-col">
          <div class="col-header">
            <div class="col-title-group">
              <span class="stage-index s${stage.id}">${stage.id}</span>
              <h2 class="col-title">${stage.name}</h2>
              <span class="col-sub">${stage.sub}</span>
            </div>
            <span class="col-count">${items.length}</span>
          </div>
          <div class="col-cards">${cards}</div>
        </section>
      `;
    }).join("")}</div>`;
  }

  return `<div class="panel" style="overflow-x:auto">
    <table class="simple-table">
      <thead>
        <tr>
          <th>学号</th>
          <th>学生 / 本科学校</th>
          <th>当前环节</th>
          <th>当前耗时</th>
          <th>1 咨询缴费</th>
          <th>来源渠道</th>
          <th>介绍人</th>
          <th>2 建群进度</th>
          <th>3 服务状态</th>
        </tr>
      </thead>
      <tbody>
        ${
          list.length === 0
            ? `<tr><td colspan="9" style="text-align:center;color:var(--text-muted);padding:32px">未找到匹配的在读学生</td></tr>`
            : list
                .map((s) => {
                  const st = STAGES.find((x) => x.id === s.stage);
                  const obCount = getOnboardingDoneCount(s);
                  const svSum = s.stage === 3 ? `${s.service.planStatus} / 答疑:${s.service.qaStatus}` : "未进入服务";
                  return `
                    <tr data-student-id="${s.id}">
                      <td class="nowrap tabular" style="font-weight:500;color:var(--text-secondary)">${escapeHtml(s.studentNo)}</td>
                      <td>
                        <div style="font-weight:600">${escapeHtml(displayName(s.consult.name))}</div>
                        <div style="font-size:12px;color:var(--text-muted)">${escapeHtml(s.consult.school)}</div>
                      </td>
                      <td class="nowrap"><span class="stage-index s${s.stage}" style="margin-right:6px">${s.stage}</span>${st.name}</td>
                      <td class="nowrap">${renderDaysChip(s, s.stage)}</td>
                      <td class="tabular nowrap">${formatMoney(s.consult.amount)} · ${escapeHtml(s.consult.payStatus)}</td>
                      <td class="nowrap">${escapeHtml(s.consult.channel)}</td>
                      <td>${escapeHtml(s.consult.referrer || "无")}</td>
                      <td class="tabular nowrap">${obCount}/3（${escapeHtml(s.onboarding.schoolSelectStatus)}）</td>
                      <td>${escapeHtml(svSum)}</td>
                    </tr>
                  `;
                })
                .join("")
        }
      </tbody>
    </table>
  </div>`;
}

function renderBoardModule(root) {
  root.innerHTML = `
    <div class="board-toolbar">
      <div class="board-toolbar-left">
        <div class="search-box">
          <svg class="search-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg>
          <input type="text" id="boardSearchInput" value="${escapeHtml(ui.search)}" placeholder="搜索学号、姓名、学校、介绍人..." autocomplete="off" />
        </div>
        <select id="boardChannelFilter" class="select-control">
          <option value="all">全部来源渠道</option>
          ${CHANNELS.map((c) => `<option value="${c}" ${ui.channel === c ? "selected" : ""}>${c}</option>`).join("")}
        </select>
      </div>
      <div class="segmented" role="group">
        <button type="button" class="seg-btn ${ui.boardView === "board" ? "active" : ""}" data-bview="board">看板</button>
        <button type="button" class="seg-btn ${ui.boardView === "list" ? "active" : ""}" data-bview="list">列表</button>
      </div>
    </div>
    <div id="boardResults"></div>
  `;

  const paintResults = () => {
    const box = document.getElementById("boardResults");
    if (!box) return;
    box.innerHTML = renderBoardResultsHtml(getFilteredStudents());
    box.querySelectorAll("[data-student-id]").forEach((el) => {
      el.addEventListener("click", () => openProfileDrawer(el.dataset.studentId));
      el.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          openProfileDrawer(el.dataset.studentId);
        }
      });
    });
  };

  paintResults();

  document.getElementById("boardSearchInput").addEventListener("input", (e) => {
    ui.search = e.target.value;
    paintResults();
  });

  document.getElementById("boardChannelFilter").addEventListener("change", (e) => {
    ui.channel = e.target.value;
    paintResults();
  });

  root.querySelectorAll("[data-bview]").forEach((btn) => {
    btn.addEventListener("click", () => {
      ui.boardView = btn.dataset.bview;
      root.querySelectorAll("[data-bview]").forEach((b) => b.classList.toggle("active", b.dataset.bview === ui.boardView));
      paintResults();
    });
  });
}

/* ---------- VIEW 3: WECHAT MONITOR (MASTER-DETAIL INBOX) ---------- */

function getChatSummary(s) {
  const msgs = s.service.chatMessages || [];
  const studentMsgs = msgs.filter((m) => m.role === "student");
  const lastStudent = studentMsgs[studentMsgs.length - 1];
  const lastAll = msgs[msgs.length - 1];

  const negativeKeywords = ["跟不上", "退费", "太难", "放弃", "卡住"];
  const hitNeg = lastStudent && negativeKeywords.find((k) => lastStudent.text.includes(k));

  let topic = "暂无近期学生提问记录。";
  if (lastStudent) {
    const masked = maskedPreview(lastStudent.text);
    topic = masked.length > 56 ? masked.slice(0, 56) + "..." : masked;
  }

  let statusAdvice = "当前问答已闭环，无需催办。";
  if (s.service.qaStatus === "超时待回复") {
    statusAdvice = `已超时等待 ${s.service.qaPendingMinutes} 分钟，建议立即企微提醒「${s.service.tutor}」进群答疑。`;
  } else if (s.service.qaStatus === "待回复") {
    statusAdvice = `已等待 ${s.service.qaPendingMinutes} 分钟，可提醒「${s.service.tutor}」尽快处理。`;
  }

  return {
    topic,
    sentiment: hitNeg ? `检测到「${hitNeg}」情绪信号，建议优先关注` : "沟通情绪平稳，无异常流失信号",
    sentimentAlert: Boolean(hitNeg),
    advice: statusAdvice,
    msgCount: msgs.length,
    lastTime: lastAll ? lastAll.time : "-"
  };
}

function renderWechatModule(root) {
  const allGroups = getManagedGroups();
  const filtered = allGroups.filter((s) => {
    if (ui.wechatFilter === "timeout") return s.service.qaStatus === "超时待回复";
    if (ui.wechatFilter === "pending") return s.service.qaStatus === "待回复";
    if (ui.wechatFilter === "closed") return s.service.qaStatus === "已闭环" || s.service.qaStatus === "正常";
    return true;
  });

  if (!filtered.some((s) => s.id === ui.activeChatStudentId) && filtered.length > 0) {
    ui.activeChatStudentId = filtered[0].id;
  }
  const active = filtered.find((s) => s.id === ui.activeChatStudentId);
  const summary = active ? getChatSummary(active) : null;

  const countTimeout = allGroups.filter((s) => s.service.qaStatus === "超时待回复").length;
  const countPending = allGroups.filter((s) => s.service.qaStatus === "待回复").length;
  const countClosed = allGroups.filter((s) => s.service.qaStatus === "已闭环" || s.service.qaStatus === "正常").length;

  const teacherOptions = active
    ? [
        active.service.tutor,
        `${active.service.planner}（规划）`,
        "教务班主任"
      ]
    : [];

  const isClosedGroup = active && active.service.qaPendingMinutes === 0 && (active.service.qaStatus === "已闭环" || active.service.qaStatus === "正常");
  const defaultRemindNote = active
    ? isClosedGroup
      ? ""
      : `请尽快在微信群回复 ${active.studentNo} 的最新提问（已等待 ${active.service.qaPendingMinutes} 分钟）`
    : "";

  root.innerHTML = `
    <div class="inbox-shell">
      <div class="inbox-list-pane">
        <div class="inbox-filters">
          <button type="button" class="filter-pill ${ui.wechatFilter === "all" ? "active" : ""}" data-wf="all">全部 (${allGroups.length})</button>
          <button type="button" class="filter-pill ${ui.wechatFilter === "timeout" ? "active" : ""}" data-wf="timeout">已超时 (${countTimeout})</button>
          <button type="button" class="filter-pill ${ui.wechatFilter === "pending" ? "active" : ""}" data-wf="pending">待回复 (${countPending})</button>
          <button type="button" class="filter-pill ${ui.wechatFilter === "closed" ? "active" : ""}" data-wf="closed">已闭环 (${countClosed})</button>
        </div>
        <div class="inbox-items">
          ${
            filtered.length === 0
              ? `<div style="padding:28px 16px;text-align:center;color:var(--text-muted);font-size:13px">该状态下暂无微信群</div>`
              : filtered
                  .map((s) => {
                    const lastMsg = s.service.chatMessages[s.service.chatMessages.length - 1];
                    const isOver = s.service.qaStatus === "超时待回复";
                    const isWait = s.service.qaStatus === "待回复";
                    const timerCls = isOver ? "danger" : isWait ? "warn" : "ok";
                    const timerTxt = isOver ? `超时 ${s.service.qaPendingMinutes}m` : isWait ? `待回 ${s.service.qaPendingMinutes}m` : "已闭环";
                    return `
                      <div class="inbox-item ${active && active.id === s.id ? "active" : ""}" data-chat-id="${s.id}">
                        <div class="inbox-item-top">
                          <span class="inbox-item-name">${escapeHtml(displayName(s.consult.name))} <span class="student-no">${escapeHtml(s.studentNo)}</span></span>
                          <span class="inbox-timer ${timerCls}">${timerTxt}</span>
                        </div>
                        <div class="inbox-item-preview">${escapeHtml(lastMsg ? lastMsg.text : "暂无最新消息")}</div>
                        <div class="inbox-item-meta">
                          <span>答疑：${escapeHtml(s.service.tutor)}</span>
                          <span>${escapeHtml(s.onboarding.targetSchool.split("·")[0] || "")}</span>
                        </div>
                      </div>
                    `;
                  })
                  .join("")
          }
        </div>
      </div>

      <div class="inbox-detail-pane">
        ${
          !active
            ? `<div style="padding:40px;text-align:center;color:var(--text-muted)">请从左侧选择一个专属微信群</div>`
            : `
          <div class="chat-head">
            <div>
              <div class="chat-head-title">${escapeHtml(active.onboarding.groupName || displayName(active.consult.name) + "专属群")}</div>
              <div class="chat-head-sub">学号 ${escapeHtml(active.studentNo)} · 目标：${escapeHtml(active.onboarding.targetSchool || "待定校")} · 答疑：${escapeHtml(active.service.tutor)} · 规划：${escapeHtml(active.service.planner)}</div>
            </div>
            <div class="chat-actions">
              <button type="button" class="btn btn-secondary btn-sm" id="btnChatOpenProfile">打开学生档案</button>
            </div>
          </div>

          <div class="chat-summary-bar">
            <div class="summary-bar-head">
              <span class="summary-bar-title">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path><polyline points="14 2 14 8 20 8"></polyline><line x1="16" y1="13" x2="8" y2="13"></line><line x1="16" y1="17" x2="8" y2="17"></line></svg>
                聊天记录 AI 总结（共 ${summary.msgCount} 条记录 · 最近 ${escapeHtml(summary.lastTime)}）
              </span>
              <button type="button" class="btn btn-secondary btn-sm" id="btnRefreshSummary">刷新总结</button>
            </div>
            <div class="summary-grid">
              <div>
                <div class="summary-point-label">最新核心提问 / 卡点</div>
                <div class="summary-point-text">${escapeHtml(summary.topic)}</div>
              </div>
              <div>
                <div class="summary-point-label">情绪状态与跟进建议</div>
                <div class="summary-point-text" style="color:${summary.sentimentAlert ? "var(--danger)" : "var(--text-primary)"}">${escapeHtml(summary.sentiment)}</div>
                <div class="summary-point-text" style="color:var(--text-secondary)">${escapeHtml(summary.advice)}</div>
              </div>
            </div>
          </div>

          <div class="chat-messages" id="chatMessagesBox">
            ${active.service.chatMessages
              .map(
                (m) => `
              <div class="msg-row ${m.role}">
                <div class="msg-meta">${escapeHtml(m.role === "student" ? displayName(m.sender) : m.sender)} · ${escapeHtml(m.time)}</div>
                <div class="msg-bubble">${escapeHtml(m.text)}</div>
              </div>`
              )
              .join("")}
          </div>

          <div class="remind-bar">
            <div class="remind-row">
              <select id="remindTeacherSelect" aria-label="选择需要提醒的企业微信老师">
                ${teacherOptions.map((opt) => `<option value="${escapeHtml(opt)}">${escapeHtml(opt)}</option>`).join("")}
              </select>
              <input type="text" id="remindNoteInput" value="${escapeHtml(defaultRemindNote)}" placeholder="${isClosedGroup ? "当前群聊已闭环，如需补充企微通知可输入说明..." : "输入给企微老师的提醒说明..."}" />
              <button type="button" class="btn ${isClosedGroup ? "btn-secondary" : "btn-primary"}" id="btnSendWecomRemind">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"></path><path d="M13.73 21a2 2 0 0 1-3.46 0"></path></svg>
                ${isClosedGroup ? "补充企微通知" : "提醒企微老师答疑"}
              </button>
            </div>
            <div class="compliance-hint">
              <span>仅作监控与企微提醒，暂不从平台直接答疑；老师在微信群内回复后将自动清零 SLA</span>
              <span class="tabular">当前等待：${active.service.qaPendingMinutes > 0 ? active.service.qaPendingMinutes + " 分钟" : "已闭环"}</span>
            </div>
          </div>
        `
        }
      </div>
    </div>
  `;

  root.querySelectorAll("[data-wf]").forEach((btn) => {
    btn.addEventListener("click", () => {
      ui.wechatFilter = btn.dataset.wf;
      renderWechatModule(root);
    });
  });

  root.querySelectorAll("[data-chat-id]").forEach((item) => {
    item.addEventListener("click", () => {
      ui.activeChatStudentId = item.dataset.chatId;
      renderWechatModule(root);
    });
  });

  if (active) {
    const msgBox = document.getElementById("chatMessagesBox");
    if (msgBox) msgBox.scrollTop = msgBox.scrollHeight;

    document.getElementById("btnChatOpenProfile").addEventListener("click", () => openProfileDrawer(active.id));

    document.getElementById("btnRefreshSummary").addEventListener("click", async () => {
      try {
        const res = await fetch(`/api/wechat/${encodeURIComponent(active.id)}/summary`, { method: "POST" });
        if (res.ok) {
          const data = await res.json();
          const s = data.summary || {};
          if (ui.activeChatStudentId !== active.id) return;
          const grid = document.querySelector(".summary-grid");
          if (grid && s.questionHighlight) {
            const pts = grid.querySelectorAll(".summary-point-text");
            if (pts[0]) pts[0].textContent = s.questionHighlight;
            if (pts[1]) pts[1].textContent = s.riskSignal;
            if (pts[2]) pts[2].textContent = s.advice;
          }
          showToast(`已调用后端刷新 AI 脱敏总结（共 ${s.msgCount || summary.msgCount} 条记录）`);
          return;
        }
      } catch (e) {}
      showToast("刷新失败，已保留当前总结");
    });

    const handleRemind = async () => {
      const targetTeacher = document.getElementById("remindTeacherSelect").value;
      const note = document.getElementById("remindNoteInput").value.trim();
      if (hasRedline(note)) return showToast("提醒含违规承诺，已阻止");
      if (isClosedGroup && !note) return showToast("请填写补充通知内容");
      if (!window.confirm(`确认记录给「${targetTeacher}」的模拟提醒？\n${maskedPreview(note)}`)) return;
      if (!await postAction("/api/wecom/remind", { studentId: active.id, targetTeacher, note },
        document.getElementById("btnSendWecomRemind"))) return;
      renderApp();
      showToast("已记录脱敏企微提醒（模拟，未外发）");
    };

    document.getElementById("btnSendWecomRemind").addEventListener("click", handleRemind);
    document.getElementById("remindNoteInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.isComposing) handleRemind();
    });
  }
}

/* ---------- VIEW: STUDENT DATABASE (YEARLY EXAM OUTCOMES) ---------- */

function findTeacherIdByName(nameStr) {
  if (!nameStr) return "";
  const hit = (appData.teachers || []).find((t) => matchesTeacher(nameStr, t.name));
  return hit ? hit.id : "";
}

function getArchivedHistoryForStudent(studentNo) {
  return (appData.historyStudents || []).find((h) => h.studentNo === studentNo) || null;
}

function getTeacherById(id) {
  return (appData.teachers || []).find((t) => t.id === id) || null;
}

function getTeacherLabel(id) {
  const t = getTeacherById(id);
  if (!t) return "未绑定";
  return t.status === "离职" ? `${t.name}(离职)` : t.name;
}

function getHistoryStudentsForTeacher(teacherId) {
  return (appData.historyStudents || []).filter((h) => h.plannerId === teacherId || h.tutorId === teacherId);
}

function calcTeacherKpi(teacherId) {
  const list = getHistoryStudentsForTeacher(teacherId);
  const stats = calcOutcomeStats(list);
  return { ...stats, list };
}

function renderTeacherOptions(selectedId, placeholderText) {
  const teachers = appData.teachers || [];
  return `<option value="">${placeholderText || "未指定"}</option>` + teachers
    .map(
      (t) =>
        `<option value="${t.id}" ${t.id === selectedId ? "selected" : ""}>${escapeHtml(t.name)} · ${escapeHtml(t.role)} (${escapeHtml(t.empNo)}${t.status === "离职" ? "·离职" : ""})</option>`
    )
    .join("");
}

function calcOutcomeStats(arr) {
  const total = arr.length;
  const firstChoice = arr.filter((x) => ["一志愿上岸", "一战上岸"].includes(x.outcome)).length;
  const transfer = arr.filter((x) => x.outcome === "调剂上岸").length;
  const admitted = firstChoice + transfer;
  const c9Or985 = arr.filter((x) => x.outcome.includes("上岸") && ["C9", "985", "985 / 双一流"].includes(x.admittedTier)).length;
  const avgTotal = total ? (arr.reduce((s, x) => s + (Number(x.totalScore) || 0), 0) / total).toFixed(1) : "0.0";
  const avgMajor = total ? (arr.reduce((s, x) => s + (Number(x.majorScore) || 0), 0) / total).toFixed(1) : "0.0";
  const referrals = arr.reduce((s, x) => s + (Number(x.referralsBrought) || 0), 0);
  const rate = total ? Math.round((admitted / total) * 100) : 0;
  const firstRate = total ? Math.round((firstChoice / total) * 100) : 0;
  return { total, firstChoice, transfer, admitted, c9Or985, avgTotal, avgMajor, referrals, rate, firstRate };
}

function renderStudentsDbModule(root) {
  const all = appData.historyStudents || [];
  const yearsPresent = Array.from(new Set(all.map((x) => Number(x.examYear)))).sort((a, b) => b - a);
  const displayYears = yearsPresent;

  const yearPool =
    ui.studentDbYear === "all"
      ? all
      : all.filter((x) => String(x.examYear) === String(ui.studentDbYear));
  const teacherFilteredPool =
    ui.studentDbTeacherId === "all"
      ? yearPool
      : yearPool.filter((x) => x.plannerId === ui.studentDbTeacherId || x.tutorId === ui.studentDbTeacherId);
  const stats = calcOutcomeStats(teacherFilteredPool);

  const q = ui.studentDbSearch.trim().toLowerCase();
  const filtered = teacherFilteredPool.filter((x) => {
    if (ui.studentDbOutcome !== "all" && x.outcome !== ui.studentDbOutcome) return false;
    if (!q) return true;
    const tNames = `${getTeacherLabel(x.plannerId)} ${getTeacherLabel(x.tutorId)}`;
    return [x.studentNo, x.name, x.school, x.appliedSchool, x.admittedSchool, tNames, x.outcome]
      .join(" ")
      .toLowerCase()
      .includes(q);
  });

  const sAll = calcOutcomeStats(all);

  root.innerHTML = `
    <div class="cohort-strip">
      <button type="button" class="cohort-card ${ui.studentDbYear === "all" ? "active" : ""}" data-year="all">
        <div class="cohort-top"><span class="cohort-year">全部年份</span><span class="cohort-count">${sAll.rate}%</span></div>
        <div class="cohort-meta">共 ${sAll.total} 人 · 一志愿 ${sAll.firstChoice} · 调剂 ${sAll.transfer}</div>
      </button>
      ${displayYears
        .map((yr) => {
          const sy = calcOutcomeStats(all.filter((x) => Number(x.examYear) === yr));
          return `
            <button type="button" class="cohort-card ${String(ui.studentDbYear) === String(yr) ? "active" : ""}" data-year="${yr}">
              <div class="cohort-top"><span class="cohort-year">${yr} 届</span><span class="cohort-count">${sy.rate}%</span></div>
              <div class="cohort-meta">${sy.admitted}/${sy.total} 上岸 · 均分 ${sy.avgTotal}</div>
            </button>
          `;
        })
        .join("")}
    </div>

    <div class="metrics-strip">
      <div class="metric-box">
        <div class="metric-label">综合上岸率（一志愿 + 调剂）</div>
        <div class="metric-value">${stats.rate}% <span style="font-size:14px;font-weight:500;color:var(--text-muted)">(${stats.admitted}/${stats.total}人)</span></div>
        <div class="metric-foot">一志愿上岸 ${stats.firstChoice} 人（${stats.firstRate}%）· 调剂 ${stats.transfer} 人</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">C9 / 985 高校录取</div>
        <div class="metric-value">${stats.c9Or985} <span style="font-size:14px;font-weight:500;color:var(--text-muted)">人</span></div>
        <div class="metric-foot">占全部上岸学员 ${stats.admitted ? Math.round((stats.c9Or985 / stats.admitted) * 100) : 0}%</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">初试平均总分 / 专业课均分</div>
        <div class="metric-value">${stats.avgTotal} <span style="font-size:14px;font-weight:500;color:var(--text-muted)">/ ${stats.avgMajor}</span></div>
        <div class="metric-foot">物理专业课核心提分指标</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">老生转介绍产出</div>
        <div class="metric-value">${stats.referrals} <span style="font-size:14px;font-weight:500;color:var(--text-muted)">人</span></div>
        <div class="metric-foot">上岸学员后续口碑带新转化</div>
      </div>
    </div>

    <div class="board-toolbar">
      <div class="board-toolbar-left">
        <div class="search-box" style="width:260px">
          <svg class="search-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg>
          <input type="text" id="stuDbSearch" value="${escapeHtml(ui.studentDbSearch)}" placeholder="搜索学号、姓名、本科/录取院校、老师..." autocomplete="off" />
        </div>
        <select id="stuDbOutcome" class="select-control">
          <option value="all">全部录取结果</option>
          <option value="一志愿上岸" ${ui.studentDbOutcome === "一志愿上岸" ? "selected" : ""}>一志愿上岸</option>
          <option value="调剂上岸" ${ui.studentDbOutcome === "调剂上岸" ? "selected" : ""}>调剂上岸</option>
          <option value="未录取" ${ui.studentDbOutcome === "未录取" ? "selected" : ""}>未录取</option>
        </select>
        <select id="stuDbTeacher" class="select-control" aria-label="按带教老师筛选">
          <option value="all">全部带教老师</option>
          ${(appData.teachers || [])
            .map((t) => `<option value="${t.id}" ${ui.studentDbTeacherId === t.id ? "selected" : ""}>${escapeHtml(t.name)}（${escapeHtml(t.role)}${t.status === "离职" ? "·离职" : ""}）</option>`)
            .join("")}
        </select>
      </div>
      <button type="button" class="btn btn-primary" id="btnAddHistoryOutcome">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><line x1="12" y1="5" x2="12" y2="19"></line><line x1="5" y1="12" x2="19" y2="12"></line></svg>
        录入考研结果
      </button>
    </div>

    <div class="panel" style="overflow-x:auto" id="stuDbResults"></div>
  `;

  const paintStuDbRows = () => {
    const qNow = ui.studentDbSearch.trim().toLowerCase();
    const pool =
      ui.studentDbYear === "all"
        ? all
        : all.filter((x) => String(x.examYear) === String(ui.studentDbYear));
    const byTch =
      ui.studentDbTeacherId === "all"
        ? pool
        : pool.filter((x) => x.plannerId === ui.studentDbTeacherId || x.tutorId === ui.studentDbTeacherId);
    const rows = byTch.filter((x) => {
      if (ui.studentDbOutcome !== "all" && x.outcome !== ui.studentDbOutcome) return false;
      if (!qNow) return true;
      const tNames = `${getTeacherLabel(x.plannerId)} ${getTeacherLabel(x.tutorId)}`;
      return [x.studentNo, x.name, x.school, x.appliedSchool, x.admittedSchool, tNames, x.outcome]
        .join(" ")
        .toLowerCase()
        .includes(qNow);
    });
    const box = document.getElementById("stuDbResults");
    if (!box) return;
    box.innerHTML = `
      <table class="simple-table">
        <thead>
          <tr>
            <th>届别</th>
            <th>学号</th>
            <th>学生 / 本科学校</th>
            <th>报考 → 最终录取院校</th>
            <th>初试总分 / 专业课</th>
            <th>录取结果</th>
            <th>带教老师</th>
            <th>口碑带新</th>
          </tr>
        </thead>
        <tbody>
          ${
            rows.length === 0
              ? `<tr><td colspan="8" style="text-align:center;color:var(--text-muted);padding:32px">未找到匹配的考研结果记录</td></tr>`
              : rows
                  .map((x) => {
                    const tagCls = x.outcome === "一志愿上岸" ? "ok" : x.outcome === "调剂上岸" ? "warn" : "danger";
                    return `
                      <tr data-his-id="${x.id}">
                        <td class="nowrap tabular" style="font-weight:600">${x.examYear} 届</td>
                        <td class="nowrap tabular" style="color:var(--text-secondary)">${escapeHtml(x.studentNo)}</td>
                        <td>
                          <div style="font-weight:600">${escapeHtml(displayName(x.name))}</div>
                          <div style="font-size:12px;color:var(--text-muted)">${escapeHtml(x.school)}</div>
                        </td>
                        <td>
                          <div style="font-weight:500">${escapeHtml(x.admittedSchool)}</div>
                          <div style="font-size:12px;color:var(--text-muted)">报考：${escapeHtml(x.appliedSchool)}</div>
                        </td>
                        <td class="tabular">
                          <div style="font-weight:600">${x.totalScore} 分</div>
                          <div style="font-size:12px;color:var(--text-muted)">${escapeHtml(x.majorDetail)}</div>
                        </td>
                        <td class="nowrap"><span class="status-tag ${tagCls}"><span class="status-dot"></span>${escapeHtml(x.outcome)}</span></td>
                        <td class="nowrap" style="font-size:12.5px;color:var(--text-secondary)">${escapeHtml(getTeacherLabel(x.plannerId))} / ${escapeHtml(getTeacherLabel(x.tutorId))}</td>
                        <td class="nowrap tabular" style="font-weight:500;color:${x.referralsBrought > 0 ? "var(--accent)" : "var(--text-muted)"}">${x.referralsBrought > 0 ? `+${x.referralsBrought} 人` : "-"}</td>
                      </tr>
                    `;
                  })
                  .join("")
          }
        </tbody>
      </table>
    `;
    box.querySelectorAll("[data-his-id]").forEach((tr) => {
      tr.addEventListener("click", () => openHistoryStudentDrawer(tr.dataset.hisId));
    });
  };

  paintStuDbRows();

  root.querySelectorAll("[data-year]").forEach((btn) => {
    btn.addEventListener("click", () => {
      ui.studentDbYear = btn.dataset.year;
      renderStudentsDbModule(root);
    });
  });

  document.getElementById("stuDbSearch").addEventListener("input", (e) => {
    ui.studentDbSearch = e.target.value;
    paintStuDbRows();
  });

  document.getElementById("stuDbOutcome").addEventListener("change", (e) => {
    ui.studentDbOutcome = e.target.value;
    paintStuDbRows();
  });

  document.getElementById("stuDbTeacher").addEventListener("change", (e) => {
    ui.studentDbTeacherId = e.target.value;
    renderStudentsDbModule(root);
  });

  document.getElementById("btnAddHistoryOutcome").addEventListener("click", () => openCreateHistoryDrawer(""));
}

function openHistoryStudentDrawer(historyId) {
  ui.selectedHistoryId = historyId;
  ui.drawerMode = "history-view";
  renderDrawer();
  document.getElementById("drawerBody").scrollTop = 0;
  showDrawerElement();
}

function openCreateHistoryDrawer(preselectBoardStudentId) {
  ui.selectedHistoryId = null;
  ui.preselectBoardStudentId = preselectBoardStudentId || "";
  ui.drawerMode = "history-create";
  renderDrawer();
  document.getElementById("drawerBody").scrollTop = 0;
  showDrawerElement();
}

/* ---------- VIEW: TEACHER DATABASE (在岗 / 离职) ---------- */

function matchesTeacher(label, name) {
  return label === name || label?.startsWith(`${name}（`) || label === `待交接（原：${name}）`;
}

function getActiveStudentsForTeacher(teacherName) {
  return appData.students.filter(
    (s) => matchesTeacher(s.service.planner, teacherName) || matchesTeacher(s.service.tutor, teacherName)
  );
}

function renderTeachersDbModule(root) {
  const teachers = appData.teachers || [];
  const activeCount = teachers.filter((t) => t.status === "在岗").length;
  const leftCount = teachers.filter((t) => t.status === "离职").length;

  const q = ui.teacherSearch.trim().toLowerCase();
  const filtered = teachers.filter((t) => {
    if (ui.teacherStatus !== "all" && t.status !== ui.teacherStatus) return false;
    if (ui.teacherRole !== "all" && t.role !== ui.teacherRole) return false;
    if (!q) return true;
    return [t.empNo, t.name, t.role, t.specialty, t.education, t.note].join(" ").toLowerCase().includes(q);
  });

  root.innerHTML = `
    <div class="board-toolbar">
      <div class="board-toolbar-left">
        <div class="inbox-filters" style="padding:0;border:none">
          <button type="button" class="filter-pill ${ui.teacherStatus === "all" ? "active" : ""}" data-tstatus="all">全部 (${teachers.length})</button>
          <button type="button" class="filter-pill ${ui.teacherStatus === "在岗" ? "active" : ""}" data-tstatus="在岗">在岗 (${activeCount})</button>
          <button type="button" class="filter-pill ${ui.teacherStatus === "离职" ? "active" : ""}" data-tstatus="离职">离职 (${leftCount})</button>
        </div>
        <select id="teacherRoleFilter" class="select-control">
          <option value="all">全部岗位</option>
          <option value="学习规划" ${ui.teacherRole === "学习规划" ? "selected" : ""}>学习规划</option>
          <option value="学科答疑" ${ui.teacherRole === "学科答疑" ? "selected" : ""}>学科答疑</option>
          <option value="教务班主任" ${ui.teacherRole === "教务班主任" ? "selected" : ""}>教务班主任</option>
        </select>
        <div class="search-box" style="width:220px">
          <svg class="search-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg>
          <input type="text" id="teacherSearchInput" value="${escapeHtml(ui.teacherSearch)}" placeholder="搜索姓名、科目、院校..." autocomplete="off" />
        </div>
      </div>
      <button type="button" class="btn btn-primary" id="btnAddTeacher">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><line x1="12" y1="5" x2="12" y2="19"></line><line x1="5" y1="12" x2="19" y2="12"></line></svg>
        新增教师
      </button>
    </div>

    <div class="panel" style="overflow-x:auto" id="tchDbResults"></div>
  `;

  const paintTeacherRows = () => {
    const qNow = ui.teacherSearch.trim().toLowerCase();
    const rows = teachers.filter((t) => {
      if (ui.teacherStatus !== "all" && t.status !== ui.teacherStatus) return false;
      if (ui.teacherRole !== "all" && t.role !== ui.teacherRole) return false;
      if (!qNow) return true;
      return [t.empNo, t.name, t.role, t.specialty, t.education, t.note].join(" ").toLowerCase().includes(qNow);
    });
    const box = document.getElementById("tchDbResults");
    if (!box) return;
    box.innerHTML = `
      <table class="simple-table">
        <thead>
          <tr>
            <th>工号 / 姓名</th>
            <th>岗位角色</th>
            <th>擅长方向与学历背景</th>
            <th>在岗状态</th>
            <th>历年考研 KPI（带考 / 上岸率）</th>
            <th>当前在带</th>
            <th>入职 / 离职日期</th>
          </tr>
        </thead>
        <tbody>
          ${
            rows.length === 0
              ? `<tr><td colspan="7" style="text-align:center;color:var(--text-muted);padding:32px">未找到匹配的教师记录</td></tr>`
              : rows
                  .map((t) => {
                    const curStu = getActiveStudentsForTeacher(t.name);
                    const kpi = calcTeacherKpi(t.id);
                    const isActive = t.status === "在岗";
                    const curCell = !isActive && curStu.length > 0
                      ? `<span style="color:var(--danger);font-weight:600">待交接 ${curStu.length} 人</span>`
                      : `<strong>${curStu.length}</strong> 人（27届）`;
                    return `
                      <tr data-teacher-id="${t.id}" style="${isActive ? "" : "opacity:0.82"}">
                        <td class="nowrap">
                          <div style="font-weight:600">${escapeHtml(t.name)} <span class="student-no">${escapeHtml(t.empNo)}</span></div>
                        </td>
                        <td class="nowrap">${escapeHtml(t.role)}</td>
                        <td>
                          <div style="font-weight:500">${escapeHtml(t.specialty)}</div>
                          <div style="font-size:12px;color:var(--text-muted)">${escapeHtml(t.education)}</div>
                        </td>
                        <td class="nowrap"><span class="status-tag ${isActive ? "ok" : "neutral"}"><span class="status-dot"></span>${escapeHtml(t.status)}</span></td>
                        <td class="nowrap tabular">
                          <div style="font-weight:600;color:${kpi.total > 0 ? "var(--text-primary)" : "var(--text-muted)"}">${kpi.total > 0 ? `${kpi.admitted}/${kpi.total} 上岸（${kpi.rate}%）` : "暂无关联战绩"}</div>
                          <div style="font-size:12px;color:var(--text-muted)">${kpi.total > 0 ? `专业课均分 ${kpi.avgMajor} · 带新 +${kpi.referrals}` : `响应 ${escapeHtml(t.avgResponse)}`}</div>
                        </td>
                        <td class="nowrap tabular">${curCell}</td>
                        <td class="nowrap tabular" style="font-size:12.5px;color:var(--text-secondary)">
                          入职 ${escapeHtml(t.joinDate)}${t.leaveDate ? `<div style="color:var(--text-muted)">离职 ${escapeHtml(t.leaveDate)}</div>` : ""}
                        </td>
                      </tr>
                    `;
                  })
                  .join("")
          }
        </tbody>
      </table>
    `;
    box.querySelectorAll("[data-teacher-id]").forEach((tr) => {
      tr.addEventListener("click", () => openTeacherDrawer(tr.dataset.teacherId));
    });
  };

  paintTeacherRows();

  root.querySelectorAll("[data-tstatus]").forEach((btn) => {
    btn.addEventListener("click", () => {
      ui.teacherStatus = btn.dataset.tstatus;
      root.querySelectorAll("[data-tstatus]").forEach((b) => b.classList.toggle("active", b.dataset.tstatus === ui.teacherStatus));
      paintTeacherRows();
    });
  });

  document.getElementById("teacherRoleFilter").addEventListener("change", (e) => {
    ui.teacherRole = e.target.value;
    paintTeacherRows();
  });

  document.getElementById("teacherSearchInput").addEventListener("input", (e) => {
    ui.teacherSearch = e.target.value;
    paintTeacherRows();
  });

  document.getElementById("btnAddTeacher").addEventListener("click", openCreateTeacherDrawer);
}

function openTeacherDrawer(teacherId) {
  ui.selectedTeacherId = teacherId;
  ui.drawerMode = "teacher-view";
  renderDrawer();
  document.getElementById("drawerBody").scrollTop = 0;
  showDrawerElement();
}

function openCreateTeacherDrawer() {
  ui.selectedTeacherId = null;
  ui.drawerMode = "teacher-create";
  renderDrawer();
  document.getElementById("drawerBody").scrollTop = 0;
  showDrawerElement();
}

/* ---------- VIEW 4: SCHOOL SELECTION DATABASE ---------- */

function getMatchingStudentsForSchool(schoolName) {
  const short = schoolName.replace(/大学|中国科学技术/g, (m) => (m === "中国科学技术" ? "中科大" : ""));
  return appData.students.filter((s) => {
    const t = s.onboarding.targetSchool || "";
    return t.includes(schoolName) || (short && t.includes(short));
  });
}

function renderSchoolsModule(root) {
  const schools = appData.schools || [];
  const q = ui.schoolSearch.trim().toLowerCase();
  const filtered = schools.filter((sch) => {
    if (ui.schoolTier !== "all" && sch.tier !== ui.schoolTier) return false;
    if (ui.schoolDifficulty !== "all" && sch.difficulty !== ui.schoolDifficulty) return false;
    if (!q) return true;
    return [sch.name, sch.college, sch.city, sch.majorCode, sch.subjects, sch.firstChoicePolicy, sch.internalNote]
      .join(" ")
      .toLowerCase()
      .includes(q);
  });

  const cSprint = schools.filter((x) => x.difficulty === "冲刺").length;
  const cSteady = schools.filter((x) => x.difficulty === "稳妥").length;
  const cSafe = schools.filter((x) => x.difficulty === "保底").length;

  root.innerHTML = `
    <div class="board-toolbar">
      <div class="board-toolbar-left">
        <div class="search-box" style="width:260px">
          <svg class="search-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg>
          <input type="text" id="schoolSearchInput" value="${escapeHtml(ui.schoolSearch)}" placeholder="搜索院校、科目、专业代码、城市..." autocomplete="off" />
        </div>
        <select id="schoolTierFilter" class="select-control">
          <option value="all">全部层次</option>
          <option value="C9 / 顶尖985" ${ui.schoolTier === "C9 / 顶尖985" ? "selected" : ""}>C9 / 顶尖985</option>
          <option value="985高校" ${ui.schoolTier === "985高校" ? "selected" : ""}>985高校</option>
          <option value="211 / 双一流" ${ui.schoolTier === "211 / 双一流" ? "selected" : ""}>211 / 双一流</option>
        </select>
        <select id="schoolDiffFilter" class="select-control">
          <option value="all">全部难易度（冲刺 ${cSprint} · 稳妥 ${cSteady} · 保底 ${cSafe}）</option>
          <option value="冲刺" ${ui.schoolDifficulty === "冲刺" ? "selected" : ""}>冲刺</option>
          <option value="稳妥" ${ui.schoolDifficulty === "稳妥" ? "selected" : ""}>稳妥</option>
          <option value="保底" ${ui.schoolDifficulty === "保底" ? "selected" : ""}>保底</option>
        </select>
      </div>
      <button type="button" class="btn btn-primary" id="btnAddSchool">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><line x1="12" y1="5" x2="12" y2="19"></line><line x1="5" y1="12" x2="19" y2="12"></line></svg>
        新增院校条目
      </button>
    </div>

    <div class="panel" style="overflow-x:auto" id="schDbResults"></div>
  `;

  const paintSchoolRows = () => {
    const qNow = ui.schoolSearch.trim().toLowerCase();
    const rows = schools.filter((sch) => {
      if (ui.schoolTier !== "all" && sch.tier !== ui.schoolTier) return false;
      if (ui.schoolDifficulty !== "all" && sch.difficulty !== ui.schoolDifficulty) return false;
      if (!qNow) return true;
      return [sch.name, sch.college, sch.city, sch.majorCode, sch.subjects, sch.firstChoicePolicy, sch.internalNote]
        .join(" ")
        .toLowerCase()
        .includes(qNow);
    });
    const box = document.getElementById("schDbResults");
    if (!box) return;
    box.innerHTML = `
      <table class="simple-table">
        <thead>
          <tr>
            <th>院校 / 学院</th>
            <th>专业与初试科目</th>
            <th>26复试线 / 报录比</th>
            <th>难易度</th>
            <th>一志愿与给分评价</th>
            <th>意向学员</th>
          </tr>
        </thead>
        <tbody>
          ${
            rows.length === 0
              ? `<tr><td colspan="6" style="text-align:center;color:var(--text-muted);padding:32px">未找到匹配的院校数据</td></tr>`
              : rows
                  .map((sch) => {
                    const matched = getMatchingStudentsForSchool(sch.name);
                    const diffCls = sch.difficulty === "冲刺" ? "danger" : sch.difficulty === "稳妥" ? "warn" : "ok";
                    return `
                      <tr data-school-id="${sch.id}">
                        <td class="nowrap">
                          <div style="font-weight:600;color:var(--text-primary)">${escapeHtml(sch.name)} · ${escapeHtml(sch.college)}</div>
                          <div style="font-size:12px;color:var(--text-muted)">${escapeHtml(sch.city)} · ${escapeHtml(sch.tier)} · ${escapeHtml(sch.quota)}</div>
                        </td>
                        <td>
                          <div style="font-weight:500">${escapeHtml(sch.subjects)}</div>
                          <div style="font-size:12px;color:var(--text-muted)">${escapeHtml(sch.majorCode)}</div>
                        </td>
                        <td class="nowrap tabular">
                          <div style="font-weight:600">${escapeHtml(sch.scoreLine26)} 分</div>
                          <div style="font-size:12px;color:var(--text-muted)">报录比 ${escapeHtml(sch.ratio)}</div>
                        </td>
                        <td class="nowrap"><span class="status-tag ${diffCls}"><span class="status-dot"></span>${escapeHtml(sch.difficulty)}</span></td>
                        <td style="font-size:12.5px;color:var(--text-secondary)">${escapeHtml(sch.firstChoicePolicy)}</td>
                        <td class="nowrap tabular" style="font-weight:500;color:${matched.length > 0 ? "var(--accent)" : "var(--text-muted)"}">${matched.length} 人</td>
                      </tr>
                    `;
                  })
                  .join("")
          }
        </tbody>
      </table>
    `;
    box.querySelectorAll("[data-school-id]").forEach((tr) => {
      tr.addEventListener("click", () => openSchoolDrawer(tr.dataset.schoolId));
    });
  };

  paintSchoolRows();

  document.getElementById("schoolSearchInput").addEventListener("input", (e) => {
    ui.schoolSearch = e.target.value;
    paintSchoolRows();
  });

  document.getElementById("schoolTierFilter").addEventListener("change", (e) => {
    ui.schoolTier = e.target.value;
    paintSchoolRows();
  });

  document.getElementById("schoolDiffFilter").addEventListener("change", (e) => {
    ui.schoolDifficulty = e.target.value;
    paintSchoolRows();
  });

  document.getElementById("btnAddSchool").addEventListener("click", openCreateSchoolDrawer);
}

function openSchoolDrawer(schoolId) {
  ui.selectedSchoolId = schoolId;
  ui.drawerMode = "school-view";
  renderDrawer();
  document.getElementById("drawerBody").scrollTop = 0;
  showDrawerElement();
}

function openCreateSchoolDrawer() {
  ui.selectedSchoolId = null;
  ui.drawerMode = "school-create";
  renderDrawer();
  document.getElementById("drawerBody").scrollTop = 0;
  showDrawerElement();
}

/* ---------- VIEW 5: ALERTS & HITL ---------- */

function renderAlertsModule(root) {
  const pendingDrafts = appData.hitlDrafts.filter((d) => d.status === "pending");

  root.innerHTML = `
    <div class="split-grid">
      <section class="panel">
        <div class="panel-head">
          <div>
            <h2 class="panel-title">HITL 人工复核队列（Human-in-the-Loop）</h2>
            <span class="panel-sub">AI 生成的 1v1 课后反馈与规划调整草稿，经老师确认后发往专属群</span>
          </div>
          <span class="status-tag ${pendingDrafts.length > 0 ? "warn" : "ok"}">${pendingDrafts.length} 条待复核</span>
        </div>
        <div class="panel-body">
          ${
            pendingDrafts.length === 0
              ? `<div style="padding:24px 0;text-align:center;color:var(--text-muted);font-size:13px">当前所有 AI 草稿均已复核处理完毕</div>`
              : pendingDrafts
                  .map((d) => {
                    const stu = appData.students.find((s) => s.id === d.studentId);
                    return `
                      <div class="hitl-item">
                        <div class="hitl-top">
                          <div>
                            <strong style="font-size:13.5px">${escapeHtml(d.title)}</strong>
                            <span class="student-no" style="margin-left:6px">${stu ? escapeHtml(stu.studentNo) : ""}</span>
                          </div>
                          <span style="font-size:12px;color:var(--text-muted)">${escapeHtml(d.createdAt)}</span>
                        </div>
                        <div class="hitl-draft">${escapeHtml(maskedPreview(d.content))}</div>
                        <div style="display:flex;justify-content:space-between;align-items:center">
                          <span style="font-size:12px">${hasRedline(d.content) ? "含违规承诺，请驳回" : "脱敏预览 · 待人工复核"}</span>
                          <div style="display:flex;gap:8px">
                            <button type="button" class="btn btn-secondary btn-sm" data-hitl-reject="${d.id}">驳回</button>
                            <button type="button" class="btn btn-secondary btn-sm" data-hitl-approve="${d.id}" ${hasRedline(d.content) ? "disabled" : ""}>复核通过</button>
                          </div>
                        </div>
                      </div>
                    `;
                  })
                  .join("")
          }
        </div>
      </section>

      <div style="display:flex;flex-direction:column;gap:18px">
        <section class="panel">
          <div class="panel-head">
            <div>
              <h2 class="panel-title">SLA 超时与滞留规则配置</h2>
              <span class="panel-sub">修改阈值后实时同步全站看板与告警判断</span>
            </div>
          </div>
          <div class="panel-body">
            ${appData.rules
              .map(
                (r) => `
              <div class="rule-row">
                <div>
                  <div class="rule-name">${escapeHtml(r.name)}</div>
                  <div class="rule-desc">${escapeHtml(r.desc)}</div>
                </div>
                <div class="rule-controls">
                  <input type="number" class="rule-input" data-rule-val="${r.id}" value="${r.value}" min="1" />
                  <span style="font-size:12.5px;color:var(--text-muted)">${r.unit}</span>
                </div>
              </div>`
              )
              .join("")}
            <div style="margin-top:12px;text-align:right">
              <button type="button" class="btn btn-secondary btn-sm" id="btnSaveRules">保存规则配置</button>
            </div>
          </div>
        </section>

        <section class="panel">
          <div class="panel-head">
            <h2 class="panel-title">最近告警与催办记录</h2>
          </div>
          <div class="panel-body">
            ${appData.alertLogs
              .slice(0, 6)
              .map(
                (l) => `
              <div class="log-item" style="margin-bottom:8px">
                <div class="log-meta"><span>${escapeHtml(l.channel)} → ${escapeHtml(l.target)}</span><span class="tabular">${escapeHtml(l.time)}</span></div>
                <div>${escapeHtml(l.summary)}</div>
              </div>`
              )
              .join("")}
          </div>
        </section>
      </div>
    </div>
  `;

  root.querySelectorAll("[data-hitl-approve]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const d = appData.hitlDrafts.find((x) => x.id === btn.dataset.hitlApprove);
      if (!d || !window.confirm("确认已人工复核此草稿？仅记录审核结果，不发群。")) return;
      if (!await postAction(`/api/hitl/${encodeURIComponent(d.id)}/approve`, { content: d.content }, btn)) return;
      renderApp();
      showToast("已记录复核通过，未发送群消息");
    });
  });

  root.querySelectorAll("[data-hitl-reject]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const d = appData.hitlDrafts.find((x) => x.id === btn.dataset.hitlReject);
      if (d) d.status = "rejected";
      saveData();
      syncChrome();
      renderAlertsModule(root);
      showToast("已驳回该条 AI 草稿");
    });
  });

  document.getElementById("btnSaveRules").addEventListener("click", () => {
    root.querySelectorAll("[data-rule-val]").forEach((inp) => {
      const r = appData.rules.find((x) => x.id === inp.dataset.ruleVal);
      if (r) r.value = Math.max(1, Number(inp.value) || r.value);
    });
    saveData();
    syncChrome();
    showToast("SLA 与滞留预警规则已保存");
  });
}

/* ---------- VIEW 5: WECHAT CLI & NODE ---------- */

function renderCliModule(root) {
  const groups = getManagedGroups();
  root.innerHTML = `
    <div class="split-grid">
      <section class="panel">
        <div class="panel-head">
          <div>
            <h2 class="panel-title">Webhook 模拟触发台（POST /api/wechat/webhook）</h2>
            <span class="panel-sub">模拟学生在专属群发消息，实时写入微信群监控面板与总览排队</span>
          </div>
        </div>
        <div class="panel-body">
          <div class="form-grid">
            <div class="field">
              <label for="cliGroupSelect">选择目标专属群</label>
              <select id="cliGroupSelect">
                ${groups.map((s) => `<option value="${s.id}">${escapeHtml(s.studentNo)} · ${escapeHtml(displayName(s.consult.name))}（${escapeHtml(s.onboarding.targetSchool || "待定校")}）</option>`).join("")}
              </select>
            </div>
            <div class="field">
              <label for="cliDelayInput">模拟已等待时长（分钟）</label>
              <input id="cliDelayInput" type="number" value="35" min="1" />
            </div>
            <div class="field full">
              <label for="cliMsgInput">模拟学生提问内容</label>
              <textarea id="cliMsgInput">老师好，请问热力学与统计物理里巨正则系综的化学势物理意义怎么结合例题理解？</textarea>
            </div>
          </div>
          <div style="margin-top:14px;display:flex;justify-content:flex-end;gap:8px">
            <button type="button" class="btn btn-primary" id="btnFireWebhook">发送模拟 Webhook 事件</button>
          </div>
        </div>
      </section>

      <section class="panel">
        <div class="panel-head">
          <div>
            <h2 class="panel-title">本地私有节点与日志</h2>
            <span class="panel-sub">代码与数据分离部署 · 已同步 ai-edu-workflow-kb（17 份 SOP）</span>
          </div>
          <span class="status-tag ok"><span class="status-dot"></span>在线</span>
        </div>
        <div class="panel-body">
          <div class="code-log" id="cliLogBox">${appData.cliLogs.map((l) => escapeHtml(l)).join("\n")}</div>
        </div>
      </section>
    </div>
  `;

  document.getElementById("btnFireWebhook").addEventListener("click", () => {
    const stuId = document.getElementById("cliGroupSelect").value;
    const mins = Math.max(1, Number(document.getElementById("cliDelayInput").value) || 15);
    const text = document.getElementById("cliMsgInput").value.trim();
    if (!text) return;
    injectStudentQuestion(stuId, text, mins, document.getElementById("btnFireWebhook"));
  });
}

async function injectStudentQuestion(stuId, text, mins, button = document.getElementById("btnSimQuestion")) {
  const s = appData.students.find((x) => x.id === stuId);
  if (!s) return;
  if (!await postAction("/api/wechat/webhook", { studentId: stuId, event: "question", text, waitMinutes: mins }, button)) return;
  renderApp();
  showToast(`已记录 ${s.studentNo} 的模拟提问`);
}

/* ---------- RIGHT STUDENT PROFILE DRAWER ---------- */

function openProfileDrawer(studentId) {
  ui.selectedStudentId = studentId;
  ui.drawerMode = "view";
  renderApp();
  renderDrawer();
  document.getElementById("drawerBody").scrollTop = 0;
  showDrawerElement();
}

function openCreateDrawer() {
  ui.drawerMode = "create";
  ui.selectedStudentId = null;
  renderDrawer();
  document.getElementById("drawerBody").scrollTop = 0;
  showDrawerElement();
}

function showDrawerElement() {
  const backdrop = document.getElementById("drawerBackdrop");
  const drawer = document.getElementById("profileDrawer");
  backdrop.hidden = false;
  drawer.setAttribute("aria-hidden", "false");
  requestAnimationFrame(() => {
    backdrop.classList.add("open");
    drawer.classList.add("open");
  });
}

function closeDrawer() {
  const backdrop = document.getElementById("drawerBackdrop");
  const drawer = document.getElementById("profileDrawer");
  backdrop.classList.remove("open");
  drawer.classList.remove("open");
  drawer.setAttribute("aria-hidden", "true");
  setTimeout(() => {
    backdrop.hidden = true;
  }, 220);
}

function renderDrawer() {
  const headerEl = document.getElementById("drawerHeader");
  const bodyEl = document.getElementById("drawerBody");
  const footerEl = document.getElementById("drawerFooter");

  if (ui.drawerMode === "history-create") {
    const boardCandidates = appData.students.filter((s) => !getArchivedHistoryForStudent(s.studentNo));
    const preId = ui.preselectBoardStudentId || (boardCandidates[0] ? boardCandidates[0].id : "");
    const linked = boardCandidates.find((s) => s.id === preId) || null;
    const isLinked = Boolean(linked);
    const linkedPlannerId = linked ? findTeacherIdByName(linked.service.planner) : "";
    const linkedTutorId = linked ? findTeacherIdByName(linked.service.tutor) : "";

    headerEl.innerHTML = `
      <div class="drawer-top-row">
        <div>
          <h2 class="drawer-title">录入考研录取结果 · 学生数据库</h2>
          <p class="drawer-subtitle">直接从业务看板引用学生基本信息与带教老师，只需补充成绩与录取结果</p>
        </div>
        <button type="button" class="icon-btn ghost" id="btnCloseDrawer" aria-label="关闭">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>
        </button>
      </div>
    `;
    bodyEl.innerHTML = `
      <section class="profile-section">
        <div class="section-head">
          <h3 class="section-title">1. 关联业务看板学员（自动带入基本信息）</h3>
        </div>
        <div class="form-grid">
          <div class="field full">
            <label for="nh_sourceStudent">选择业务看板学员（无需重复填写学号/学校/带教老师）</label>
            <select id="nh_sourceStudent">
              ${boardCandidates
                .map(
                  (s) =>
                    `<option value="${s.id}" ${s.id === preId ? "selected" : ""}>${escapeHtml(s.studentNo)} · ${escapeHtml(displayName(s.consult.name))}（${escapeHtml(s.onboarding.targetSchool || "待定校")}）</option>`
                )
                .join("")}
              <option value="__manual__" ${!isLinked ? "selected" : ""}>手动补录历年老生（不在当前业务看板中）</option>
            </select>
          </div>
        </div>

        ${
          isLinked
            ? `
          <div class="log-item" style="margin-top:12px">
            <div class="log-meta"><span>已从业务看板自动带入（免重复录入）</span><span class="tabular">${escapeHtml(linked.studentNo)}</span></div>
            <div style="font-size:12.5px;line-height:1.65;color:var(--text-primary)">
              <div><strong>学生：</strong>${escapeHtml(displayName(linked.consult.name))} · ${escapeHtml(linked.consult.school)}</div>
              <div><strong>报考目标：</strong>${escapeHtml(linked.onboarding.targetSchool || "待定校")}</div>
              <div><strong>来源 / 介绍人：</strong>${escapeHtml(linked.consult.channel)} / ${escapeHtml(linked.consult.referrer || "无")}</div>
              <div><strong>自动关联带教老师（KPI）：</strong>规划 ${escapeHtml(getTeacherLabel(linkedPlannerId))} · 答疑 ${escapeHtml(getTeacherLabel(linkedTutorId))}</div>
            </div>
          </div>`
            : `
          <div class="form-grid" style="margin-top:12px">
            <div class="field"><label for="nh_no">学号 *</label><input id="nh_no" placeholder="例如：PF26006" /></div>
            <div class="field"><label for="nh_name">学生姓名 *</label><input id="nh_name" placeholder="例如：周子墨" /></div>
            <div class="field full"><label for="nh_school">本科学校</label><input id="nh_school" placeholder="例如：西北工业大学 · 物理学院" /></div>
            <div class="field full"><label for="nh_applied">报考院校</label><input id="nh_applied" placeholder="例如：南京大学 · 物理学" /></div>
            <div class="field"><label for="nh_plannerId">关联规划老师（用于 KPI）</label><select id="nh_plannerId">${renderTeacherOptions("", "请选择规划老师")}</select></div>
            <div class="field"><label for="nh_tutorId">关联答疑老师（用于 KPI）</label><select id="nh_tutorId">${renderTeacherOptions("", "请选择答疑老师")}</select></div>
          </div>`
        }
      </section>

      <section class="profile-section" style="border-bottom:none">
        <div class="section-head">
          <h3 class="section-title">2. 仅需补充考研成绩与录取结果</h3>
        </div>
        <div class="form-grid">
          <div class="field">
            <label for="nh_year">考研届别</label>
            <select id="nh_year">
              <option value="2027" ${isLinked ? "selected" : ""}>2027 届</option>
              <option value="2026" ${!isLinked ? "selected" : ""}>2026 届</option>
              <option value="2025">2025 届</option>
              <option value="2024">2024 届</option>
            </select>
          </div>
          <div class="field">
            <label for="nh_outcome">录取结果 *</label>
            <select id="nh_outcome">
              <option value="一志愿上岸" selected>一志愿上岸</option>
              <option value="调剂上岸">调剂上岸</option>
              <option value="未录取">未录取</option>
            </select>
          </div>
          <div class="field full"><label for="nh_admitted">最终录取院校 *</label><input id="nh_admitted" value="${escapeHtml(isLinked ? linked.onboarding.targetSchool : "")}" placeholder="一志愿已默认带入目标院校，调剂可修改" /></div>
          <div class="field"><label for="nh_total">初试总分</label><input id="nh_total" type="number" placeholder="例如：378" /></div>
          <div class="field"><label for="nh_major">专业课成绩</label><input id="nh_major" type="number" placeholder="例如：128" /></div>
          <div class="field"><label for="nh_tier">录取层次</label><select id="nh_tier"><option value="C9">C9</option><option value="985">985</option><option value="211">211</option><option value="-">其他 / 未录取</option></select></div>
          <div class="field"><label for="nh_ref">口碑带新人数</label><input id="nh_ref" type="number" min="0" value="0" /></div>
          <div class="field full"><label for="nh_note">考后复盘与经验备注</label><textarea id="nh_note" placeholder="记录上岸经验或复试亮点..."></textarea></div>
        </div>
      </section>
    `;
    footerEl.innerHTML = `
      <button type="button" class="btn btn-secondary" id="btnCancelHis">取消</button>
      <button type="button" class="btn btn-primary" id="btnSubmitHis">保存录取结果并更新教师 KPI</button>
    `;
    document.getElementById("btnCloseDrawer").addEventListener("click", closeDrawer);
    document.getElementById("btnCancelHis").addEventListener("click", closeDrawer);
    document.getElementById("nh_sourceStudent").addEventListener("change", (e) => {
      ui.preselectBoardStudentId = e.target.value === "__manual__" ? "__manual__" : e.target.value;
      renderDrawer();
    });
    document.getElementById("nh_outcome").addEventListener("change", (e) => {
      const admInp = document.getElementById("nh_admitted");
      const tierSel = document.getElementById("nh_tier");
      if (e.target.value === "未录取") {
        admInp.value = "未录取";
        tierSel.value = "-";
      } else if (admInp.value === "未录取") {
        admInp.value = isLinked ? linked.onboarding.targetSchool : "";
        tierSel.value = "C9";
      }
    });
    document.getElementById("btnSubmitHis").addEventListener("click", async (e) => {
      let studentNo, name, school, appliedSchool, plannerId, tutorId;
      if (isLinked) {
        studentNo = linked.studentNo;
        name = linked.consult.name;
        school = linked.consult.school;
        appliedSchool = linked.onboarding.targetSchool || "待定校";
        plannerId = linkedPlannerId;
        tutorId = linkedTutorId;
      } else {
        studentNo = document.getElementById("nh_no").value.trim();
        name = document.getElementById("nh_name").value.trim();
        if (
          !validateRequiredFields([
            { id: "nh_no", msg: "请输入学号" },
            { id: "nh_name", msg: "请输入学生姓名" }
          ])
        ) {
          return;
        }
        if (!uniqueStudentNo("nh_no")) return;
        studentNo = studentNo.toUpperCase();
        school = document.getElementById("nh_school").value.trim() || "-";
        appliedSchool = document.getElementById("nh_applied").value.trim() || "-";
        plannerId = document.getElementById("nh_plannerId").value;
        tutorId = document.getElementById("nh_tutorId").value;
      }
      const admittedSchool = document.getElementById("nh_admitted").value.trim() || appliedSchool;
      const outcome = {
        id: "his-" + Date.now(),
        examYear: document.getElementById("nh_year").value || "2027",
        studentNo,
        name,
        school,
        appliedSchool,
        admittedSchool,
        admittedTier: document.getElementById("nh_tier").value,
        totalScore: Number(document.getElementById("nh_total").value) || 0,
        majorScore: Number(document.getElementById("nh_major").value) || 0,
        majorDetail: `专业课 ${document.getElementById("nh_major").value || 0} 分`,
        outcome: document.getElementById("nh_outcome").value,
        plannerId,
        tutorId,
        referralsBrought: Number(document.getElementById("nh_ref").value) || 0,
        note: document.getElementById("nh_note").value.trim()
      };
      if (isLinked) {
        if (!window.confirm(`确认将 ${studentNo} 从在读看板转入成果库？`)) return;
        if (!await postAction(`/api/students/${encodeURIComponent(linked.id)}/archive`, outcome, e.currentTarget)) return;
      } else {
        appData.historyStudents.unshift(outcome);
        if (!await saveData()) {
          appData.historyStudents = appData.historyStudents.filter(h => h !== outcome);
          return;
        }
      }
      closeDrawer();
      ui.nav = "students-db";
      ui.studentDbYear = outcome.examYear;
      ui.studentDbSearch = "";
      renderApp();
      showToast(`已归档 ${studentNo}（${displayName(name)}）录取结果，教师 KPI 已同步更新`);
    });
    return;
  }

  if (ui.drawerMode === "history-view") {
    const h = (appData.historyStudents || []).find((x) => x.id === ui.selectedHistoryId);
    if (!h) return;
    headerEl.innerHTML = `
      <div class="drawer-top-row">
        <div>
          <h2 class="drawer-title">${escapeHtml(displayName(h.name))} <span class="student-no" style="font-size:14px;margin-left:6px">${escapeHtml(h.studentNo)}</span></h2>
          <p class="drawer-subtitle">${h.examYear} 届考研成果档案 · ${escapeHtml(h.school)}</p>
        </div>
        <button type="button" class="icon-btn ghost" id="btnCloseDrawer" aria-label="关闭">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>
        </button>
      </div>
    `;
    bodyEl.innerHTML = `
      <section class="profile-section">
        <div class="section-head">
          <h3 class="section-title">学生基本信息</h3>
          <span class="status-tag ${h.outcome === "一志愿上岸" ? "ok" : h.outcome === "调剂上岸" ? "warn" : "danger"}">${escapeHtml(h.outcome)}</span>
        </div>
        <div class="form-grid">
          <div class="field">
            <label for="eh_year">考研届别</label>
            <select id="eh_year">
              ${Array.from(new Set([2027, 2026, 2025, 2024, Number(h.examYear)]))
                .sort((a, b) => b - a)
                .map((y) => `<option value="${y}" ${Number(h.examYear) === y ? "selected" : ""}>${y} 届</option>`)
                .join("")}
            </select>
          </div>
          <div class="field"><label for="eh_no">学号</label><input id="eh_no" value="${escapeHtml(h.studentNo)}" /></div>
          <div class="field"><label for="eh_name">学生姓名</label><input id="eh_name" value="${escapeHtml(h.name)}" /></div>
          <div class="field"><label for="eh_school">本科学校</label><input id="eh_school" value="${escapeHtml(h.school)}" /></div>
          <div class="field"><label for="eh_channel">来源渠道</label><input id="eh_channel" value="${escapeHtml(h.channel || "")}" /></div>
          <div class="field"><label for="eh_referrer">介绍人</label><input id="eh_referrer" value="${escapeHtml(h.referrer || "")}" /></div>
        </div>
      </section>

      <section class="profile-section" style="border-bottom:none">
        <div class="section-head">
          <h3 class="section-title">成绩与录取结果</h3>
        </div>
        <div class="form-grid">
          <div class="field"><label for="eh_total">初试总分</label><input id="eh_total" type="number" value="${escapeHtml(h.totalScore)}" /></div>
          <div class="field"><label for="eh_major">专业课成绩</label><input id="eh_major" type="number" value="${escapeHtml(h.majorScore)}" /></div>
          <div class="field full"><label for="eh_majorDetail">专业课分项明细</label><input id="eh_majorDetail" value="${escapeHtml(h.majorDetail)}" /></div>
          <div class="field"><label for="eh_applied">报考院校</label><input id="eh_applied" value="${escapeHtml(h.appliedSchool)}" /></div>
          <div class="field"><label for="eh_admitted">最终录取院校</label><input id="eh_admitted" value="${escapeHtml(h.admittedSchool)}" /></div>
          <div class="field">
            <label for="eh_outcome">录取结果</label>
            <select id="eh_outcome">
              ${["一志愿上岸", "调剂上岸", "未录取"].map((o) => `<option value="${o}" ${h.outcome === o ? "selected" : ""}>${o}</option>`).join("")}
            </select>
          </div>
          <div class="field">
            <label for="eh_tier">录取层次</label>
            <select id="eh_tier">
              ${["C9", "985", "211", "-"].map((t) => `<option value="${t}" ${h.admittedTier === t ? "selected" : ""}>${t === "-" ? "其他 / 未录取" : t}</option>`).join("")}
            </select>
          </div>
          <div class="field"><label for="eh_plannerId">关联规划老师（联动 KPI）</label><select id="eh_plannerId">${renderTeacherOptions(h.plannerId, "请选择规划老师")}</select></div>
          <div class="field"><label for="eh_tutorId">关联答疑老师（联动 KPI）</label><select id="eh_tutorId">${renderTeacherOptions(h.tutorId, "请选择答疑老师")}</select></div>
          <div class="field"><label for="eh_ref">口碑带新人数</label><input id="eh_ref" type="number" min="0" value="${escapeHtml(h.referralsBrought)}" /></div>
          <div class="field full"><label for="eh_note">考后复盘与经验备注</label><textarea id="eh_note">${escapeHtml(h.note)}</textarea></div>
        </div>
      </section>
    `;
    footerEl.innerHTML = `
      <button type="button" class="btn btn-secondary" id="btnCloseHistoryFoot">关闭</button>
      <button type="button" class="btn btn-primary" id="btnSaveHistory">保存学生信息</button>
    `;
    document.getElementById("btnCloseDrawer").addEventListener("click", closeDrawer);
    document.getElementById("btnCloseHistoryFoot").addEventListener("click", closeDrawer);
    document.getElementById("btnSaveHistory").addEventListener("click", () => {
      if (!uniqueStudentNo("eh_no", h)) return;
      h.channel = document.getElementById("eh_channel").value.trim();
      h.referrer = document.getElementById("eh_referrer").value.trim();
      h.examYear = Number(document.getElementById("eh_year").value) || h.examYear;
      h.studentNo = document.getElementById("eh_no").value.trim() || h.studentNo;
      h.name = document.getElementById("eh_name").value.trim() || h.name;
      h.school = document.getElementById("eh_school").value.trim();
      h.totalScore = Number(document.getElementById("eh_total").value);
      h.majorScore = Number(document.getElementById("eh_major").value);
      h.majorDetail = document.getElementById("eh_majorDetail").value.trim();
      h.appliedSchool = document.getElementById("eh_applied").value.trim();
      h.admittedSchool = document.getElementById("eh_admitted").value.trim();
      h.outcome = document.getElementById("eh_outcome").value;
      h.admittedTier = document.getElementById("eh_tier").value;
      h.referralsBrought = Number(document.getElementById("eh_ref").value) || 0;
      h.plannerId = document.getElementById("eh_plannerId").value;
      h.tutorId = document.getElementById("eh_tutorId").value;
      h.note = document.getElementById("eh_note").value.trim();
      saveData();
      renderApp();
      renderDrawer();
      showToast(`已保存 ${h.studentNo}（${displayName(h.name)}）的学生信息`);
    });
    return;
  }

  if (ui.drawerMode === "teacher-create") {
    const nextEmp = "T" + String((appData.teachers || []).length + 1).padStart(3, "0");
    headerEl.innerHTML = `
      <div class="drawer-top-row">
        <div>
          <h2 class="drawer-title">新增教师档案 · 教师数据库</h2>
          <p class="drawer-subtitle">自动分配工号 ${nextEmp}，支持记录在岗/离职与擅长科目</p>
        </div>
        <button type="button" class="icon-btn ghost" id="btnCloseDrawer" aria-label="关闭">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>
        </button>
      </div>
    `;
    bodyEl.innerHTML = `
      <div class="profile-section" style="border-bottom:none">
        <div class="form-grid">
          <div class="field"><label for="nt_empNo">工号</label><input id="nt_empNo" value="${nextEmp}" /></div>
          <div class="field"><label for="nt_name">教师姓名 *</label><input id="nt_name" placeholder="例如：林致远" /></div>
          <div class="field">
            <label for="nt_role">岗位角色</label>
            <select id="nt_role">
              <option value="学习规划">学习规划</option>
              <option value="学科答疑" selected>学科答疑</option>
              <option value="教务班主任">教务班主任</option>
            </select>
          </div>
          <div class="field">
            <label for="nt_status">在岗状态</label>
            <select id="nt_status">
              <option value="在岗" selected>在岗</option>
              <option value="离职">离职</option>
            </select>
          </div>
          <div class="field full"><label for="nt_specialty">擅长科目 / 负责方向 *</label><input id="nt_specialty" placeholder="例如：量子力学 / 理论力学答疑" /></div>
          <div class="field full"><label for="nt_education">学历背景</label><input id="nt_education" placeholder="例如：南京大学 · 物理学硕士" /></div>
          <div class="field"><label for="nt_joinDate">入职日期</label><input id="nt_joinDate" type="date" value="${TODAY_STR}" /></div>
          <div class="field"><label for="nt_leaveDate">离职日期（离职填写）</label><input id="nt_leaveDate" type="date" /></div>
          <div class="field full"><label for="nt_note">备注 / 交接说明</label><textarea id="nt_note"></textarea></div>
        </div>
      </div>
    `;
    footerEl.innerHTML = `
      <button type="button" class="btn btn-secondary" id="btnCancelTch">取消</button>
      <button type="button" class="btn btn-primary" id="btnSubmitTch">保存到教师数据库</button>
    `;
    document.getElementById("btnCloseDrawer").addEventListener("click", closeDrawer);
    document.getElementById("btnCancelTch").addEventListener("click", closeDrawer);
    document.getElementById("btnSubmitTch").addEventListener("click", () => {
      const name = document.getElementById("nt_name").value.trim();
      const specialty = document.getElementById("nt_specialty").value.trim();
      if (
        !validateRequiredFields([
          { id: "nt_name", msg: "请输入教师姓名" },
          { id: "nt_specialty", msg: "请输入擅长科目或负责方向" }
        ])
      ) {
        return;
      }
      const empNo = document.getElementById("nt_empNo").value.trim().toUpperCase() || nextEmp;
      if (appData.teachers.some(t => t.empNo.toUpperCase() === empNo)) return showToast("工号已存在");
      if (appData.teachers.some(t => t.name === name)) return showToast("同名教师请添加姓名后缀以区分");
      appData.teachers.unshift({
        id: "tch-" + Date.now(),
        empNo,
        name,
        role: document.getElementById("nt_role").value,
        specialty,
        education: document.getElementById("nt_education").value.trim() || "-",
        status: document.getElementById("nt_status").value,
        avgResponse: "-",
        historyStudents: 0,
        joinDate: document.getElementById("nt_joinDate").value || TODAY_STR,
        leaveDate: document.getElementById("nt_leaveDate").value || "",
        note: document.getElementById("nt_note").value.trim()
      });
      saveData();
      closeDrawer();
      renderApp();
      showToast(`已新增教师「${name}」`);
    });
    return;
  }

  if (ui.drawerMode === "teacher-view") {
    const t = (appData.teachers || []).find((x) => x.id === ui.selectedTeacherId);
    if (!t) return;
    const assigned = getActiveStudentsForTeacher(t.name);
    const kpi = calcTeacherKpi(t.id);
    headerEl.innerHTML = `
      <div class="drawer-top-row">
        <div>
          <h2 class="drawer-title">${escapeHtml(t.name)} <span class="student-no" style="font-size:14px;margin-left:6px">${escapeHtml(t.empNo)}</span></h2>
          <p class="drawer-subtitle">${escapeHtml(t.role)} · ${escapeHtml(t.education)}</p>
        </div>
        <button type="button" class="icon-btn ghost" id="btnCloseDrawer" aria-label="关闭">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>
        </button>
      </div>
    `;
    bodyEl.innerHTML = `
      <section class="profile-section">
        <div class="section-head">
          <h3 class="section-title">历年考研带教 KPI 统计（自动联动学生数据库）</h3>
          <span class="section-badge tabular">关联战绩 ${kpi.total} 人</span>
        </div>
        <div class="form-grid">
          <div class="log-item">
            <div class="log-meta"><span>综合上岸率</span><span>一志愿 ${kpi.firstChoice} · 调剂 ${kpi.transfer}</span></div>
            <div style="font-size:18px;font-weight:700" class="tabular">${kpi.total ? `${kpi.rate}% (${kpi.admitted}/${kpi.total})` : "-"}</div>
          </div>
          <div class="log-item">
            <div class="log-meta"><span>学员初试均分 / 专业课</span><span>口碑带新 +${kpi.referrals}</span></div>
            <div style="font-size:18px;font-weight:700" class="tabular">${kpi.total ? `${kpi.avgTotal} / ${kpi.avgMajor}` : "-"}</div>
          </div>
        </div>
        <div class="log-list">
          ${
            kpi.list.length === 0
              ? `<div class="log-item" style="color:var(--text-muted)">暂无关联的历史考研学生记录</div>`
              : kpi.list
                  .map(
                    (h) => `
                <div class="log-item" style="display:flex;align-items:center;justify-content:space-between;cursor:pointer" data-jump-his="${h.id}">
                  <div>
                    <strong>${h.examYear}届 ${escapeHtml(displayName(h.name))}</strong>
                    <span class="student-no" style="margin-left:5px">${escapeHtml(h.studentNo)}</span>
                    <span style="margin-left:8px;color:var(--text-secondary)">${escapeHtml(h.admittedSchool)} · ${h.totalScore}分</span>
                  </div>
                  <span style="color:var(--accent);font-size:12px">${escapeHtml(h.outcome)} →</span>
                </div>`
                  )
                  .join("")
          }
        </div>
      </section>

      <section class="profile-section">
        <div class="section-head">
          <h3 class="section-title">教师档案与在岗状态</h3>
          <span class="status-tag ${t.status === "在岗" ? "ok" : "neutral"}"><span class="status-dot"></span>${escapeHtml(t.status)}</span>
        </div>
        ${
          assigned.length > 0
            ? `<div class="handover-alert" id="handoverBox" style="display:${t.status === "离职" ? "block" : "none"}">
                <strong>待交接 ${assigned.length} 人</strong>。离职前必须交接给在岗同事：
                <select id="et_handoverTarget" style="margin-top:8px;width:100%;height:30px;border:1px solid var(--border);border-radius:6px;padding:0 8px;background:#fff;font-size:12.5px">
                  <option value="">请选择在岗接替教师</option>
                  ${(appData.teachers || [])
                    .filter((x) => x.status === "在岗" && x.id !== t.id)
                    .map((x) => `<option value="${escapeHtml(x.id)}">交接给：${escapeHtml(x.empNo)} ${escapeHtml(x.name)}（${escapeHtml(x.role)}）</option>`)
                    .join("")}
                </select>
              </div>`
            : ""
        }
        <div class="form-grid">
          <div class="field">
            <label for="et_status">在岗状态</label>
            <select id="et_status">
              <option value="在岗" ${t.status === "在岗" ? "selected" : ""}>在岗</option>
              <option value="离职" ${t.status === "离职" ? "selected" : ""}>离职</option>
            </select>
          </div>
          <div class="field">
            <label for="et_role">岗位角色</label>
            <select id="et_role">
              ${["学习规划", "学科答疑", "教务班主任"].map((o) => `<option value="${o}" ${t.role === o ? "selected" : ""}>${o}</option>`).join("")}
            </select>
          </div>
          <div class="field full"><label for="et_specialty">擅长科目 / 负责方向</label><input id="et_specialty" value="${escapeHtml(t.specialty)}" /></div>
          <div class="field full"><label for="et_education">学历背景</label><input id="et_education" value="${escapeHtml(t.education)}" /></div>
          <div class="field"><label for="et_joinDate">入职日期</label><input id="et_joinDate" type="date" value="${escapeHtml(t.joinDate)}" /></div>
          <div class="field"><label for="et_leaveDate">离职日期</label><input id="et_leaveDate" type="date" value="${escapeHtml(t.leaveDate)}" /></div>
          <div class="field full"><label for="et_note">备注 / 离职交接说明</label><textarea id="et_note">${escapeHtml(t.note)}</textarea></div>
        </div>
      </section>

      <section class="profile-section">
        <div class="section-head">
          <h3 class="section-title">当前在带 27 届学员</h3>
          <span class="section-badge tabular">${assigned.length} 人（累计带生 ${t.historyStudents} 人）</span>
        </div>
        <div class="log-list">
          ${
            assigned.length === 0
              ? `<div class="log-item" style="color:var(--text-muted)">当前无在带学员</div>`
              : assigned
                  .map(
                    (s) => `
                <div class="log-item" style="display:flex;align-items:center;justify-content:space-between;cursor:pointer" data-jump-stu="${s.id}">
                  <div>
                    <strong>${escapeHtml(displayName(s.consult.name))}</strong>
                    <span class="student-no" style="margin-left:6px">${escapeHtml(s.studentNo)}</span>
                    <span style="margin-left:8px;color:var(--text-muted)">${escapeHtml(s.onboarding.targetSchool || "待定校")}</span>
                  </div>
                  <span style="color:var(--accent);font-size:12px">查看档案 →</span>
                </div>`
                  )
                  .join("")
          }
        </div>
      </section>
    `;
    footerEl.innerHTML = `
      <button type="button" class="btn btn-secondary" id="btnCloseTchFoot">关闭</button>
      <button type="button" class="btn btn-primary" id="btnSaveTch">保存教师档案</button>
    `;
    document.getElementById("btnCloseDrawer").addEventListener("click", closeDrawer);
    document.getElementById("btnCloseTchFoot").addEventListener("click", closeDrawer);
    const statusSel = document.getElementById("et_status");
    const handoverBox = document.getElementById("handoverBox");
    if (statusSel && handoverBox) {
      statusSel.addEventListener("change", () => {
        handoverBox.style.display = statusSel.value === "离职" ? "block" : "none";
      });
    }

    document.getElementById("btnSaveTch").addEventListener("click", async (e) => {
      const nextStatus = document.getElementById("et_status").value;
      const handoverSel = document.getElementById("et_handoverTarget");
      const repTeacher = nextStatus === "离职" && handoverSel ? getTeacherById(handoverSel.value) : null;
      const handoverTo = repTeacher?.name;
      if (nextStatus === "离职" && assigned.length > 0 && !handoverTo) {
        handoverSel.focus();
        return showToast(`待交接 ${assigned.length} 人，请先选择接替教师`);
      }
      const changes = {
        status: nextStatus,
        role: document.getElementById("et_role").value,
        specialty: document.getElementById("et_specialty").value.trim(),
        education: document.getElementById("et_education").value.trim(),
        joinDate: document.getElementById("et_joinDate").value,
        leaveDate: nextStatus === "离职" ? document.getElementById("et_leaveDate").value || TODAY_STR : "",
        note: document.getElementById("et_note").value.trim()
      };
      if (nextStatus === "离职" && (t.status !== nextStatus || assigned.length)) {
        if (!window.confirm(`确认办理「${t.name}」离职${handoverTo ? `并交接 ${assigned.length} 人给${handoverTo}` : ""}？`)) return;
        if (!await postAction(`/api/teachers/${encodeURIComponent(t.id)}/offboard`, {
          handoverToTeacherId: repTeacher?.id, leaveDate: changes.leaveDate
        }, e.currentTarget)) return;
      }
      Object.assign(getTeacherById(t.id), changes);
      if (!await saveData()) return;
      renderApp();
      renderDrawer();
      showToast(handoverTo ? `已将名下学员交接给「${handoverTo}」并更新教师状态` : `已更新教师「${t.name}」档案（${nextStatus}）`);
    });
    bodyEl.querySelectorAll("[data-jump-stu]").forEach((el) => {
      el.addEventListener("click", () => openProfileDrawer(el.dataset.jumpStu));
    });
    bodyEl.querySelectorAll("[data-jump-his]").forEach((el) => {
      el.addEventListener("click", () => openHistoryStudentDrawer(el.dataset.jumpHis));
    });
    return;
  }

  if (ui.drawerMode === "school-create") {
    headerEl.innerHTML = `
      <div class="drawer-top-row">
        <div>
          <h2 class="drawer-title">新增院校条目 · 择校数据库</h2>
          <p class="drawer-subtitle">沉淀物理考研目标院校的科目、分数线与内部择校评估</p>
        </div>
        <button type="button" class="icon-btn ghost" id="btnCloseDrawer" aria-label="关闭">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>
        </button>
      </div>
    `;
    bodyEl.innerHTML = `
      <div class="profile-section" style="border-bottom:none">
        <div class="form-grid">
          <div class="field"><label for="ns_name">院校名称 *</label><input id="ns_name" placeholder="例如：中山大学" /></div>
          <div class="field"><label for="ns_college">学院</label><input id="ns_college" value="物理学院" /></div>
          <div class="field"><label for="ns_city">所在城市</label><input id="ns_city" placeholder="例如：广州" /></div>
          <div class="field">
            <label for="ns_tier">院校层次</label>
            <select id="ns_tier">
              <option value="C9 / 顶尖985">C9 / 顶尖985</option>
              <option value="985高校" selected>985高校</option>
              <option value="211 / 双一流">211 / 双一流</option>
            </select>
          </div>
          <div class="field"><label for="ns_majorCode">专业代码</label><input id="ns_majorCode" value="070200 物理学" /></div>
          <div class="field">
            <label for="ns_difficulty">难易度</label>
            <select id="ns_difficulty">
              <option value="冲刺">冲刺</option>
              <option value="稳妥" selected>稳妥</option>
              <option value="保底">保底</option>
            </select>
          </div>
          <div class="field full"><label for="ns_subjects">初试专业课科目 *</label><input id="ns_subjects" placeholder="例如：量子力学 + 普通物理" /></div>
          <div class="field"><label for="ns_scoreLine26">26年复试线</label><input id="ns_scoreLine26" type="number" value="325" /></div>
          <div class="field"><label for="ns_ratio">报录比</label><input id="ns_ratio" value="4.5 : 1" /></div>
          <div class="field"><label for="ns_quota">统招人数</label><input id="ns_quota" value="统招 40 人" /></div>
          <div class="field"><label for="ns_policy">一志愿与给分评价</label><input id="ns_policy" value="保护一志愿 · 给分公允" /></div>
          <div class="field full"><label for="ns_books">参考书目</label><input id="ns_books" placeholder="周世勋《量子力学》、程守洙《普通物理学》" /></div>
          <div class="field full"><label for="ns_note">内部择校建议与避坑说明</label><textarea id="ns_note" placeholder="记录真题风格、适合学员画像、复试偏好等..."></textarea></div>
        </div>
      </div>
    `;
    footerEl.innerHTML = `
      <button type="button" class="btn btn-secondary" id="btnCancelSchool">取消</button>
      <button type="button" class="btn btn-primary" id="btnSubmitSchool">保存到择校数据库</button>
    `;
    document.getElementById("btnCloseDrawer").addEventListener("click", closeDrawer);
    document.getElementById("btnCancelSchool").addEventListener("click", closeDrawer);
    document.getElementById("btnSubmitSchool").addEventListener("click", () => {
      const name = document.getElementById("ns_name").value.trim();
      const subjects = document.getElementById("ns_subjects").value.trim();
      if (
        !validateRequiredFields([
          { id: "ns_name", msg: "请输入院校名称" },
          { id: "ns_subjects", msg: "请输入初试专业课科目" }
        ])
      ) {
        return;
      }
      const item = {
        id: "sch-" + Date.now(),
        name,
        college: document.getElementById("ns_college").value.trim() || "物理学院",
        city: document.getElementById("ns_city").value.trim() || "-",
        tier: document.getElementById("ns_tier").value,
        majorCode: document.getElementById("ns_majorCode").value.trim() || "070200 物理学",
        subjects,
        scoreLine26: Number(document.getElementById("ns_scoreLine26").value) || 320,
        scoreHistory: `26年 ${document.getElementById("ns_scoreLine26").value || 320}`,
        ratio: document.getElementById("ns_ratio").value.trim() || "-",
        quota: document.getElementById("ns_quota").value.trim() || "-",
        difficulty: document.getElementById("ns_difficulty").value,
        firstChoicePolicy: document.getElementById("ns_policy").value.trim() || "-",
        books: document.getElementById("ns_books").value.trim() || "-",
        retestWeight: "初试 60% + 复试 40%",
        internalNote: document.getElementById("ns_note").value.trim() || ""
      };
      appData.schools.unshift(item);
      saveData();
      closeDrawer();
      renderApp();
      showToast(`已新增院校「${name}」`);
    });
    return;
  }

  if (ui.drawerMode === "school-view") {
    const sch = (appData.schools || []).find((x) => x.id === ui.selectedSchoolId);
    if (!sch) return;
    const matched = getMatchingStudentsForSchool(sch.name);
    headerEl.innerHTML = `
      <div class="drawer-top-row">
        <div>
          <h2 class="drawer-title">${escapeHtml(sch.name)} · ${escapeHtml(sch.college)}</h2>
          <p class="drawer-subtitle">${escapeHtml(sch.city)} · ${escapeHtml(sch.tier)} · ${escapeHtml(sch.majorCode)}</p>
        </div>
        <button type="button" class="icon-btn ghost" id="btnCloseDrawer" aria-label="关闭">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>
        </button>
      </div>
    `;
    bodyEl.innerHTML = `
      <section class="profile-section">
        <div class="section-head">
          <h3 class="section-title">招考核心指标与科目</h3>
          <span class="section-badge tabular">${escapeHtml(sch.quota)} · 报录比 ${escapeHtml(sch.ratio)}</span>
        </div>
        <div class="form-grid">
          <div class="field full"><label for="es_subjects">初试专业课科目</label><input id="es_subjects" value="${escapeHtml(sch.subjects)}" /></div>
          <div class="field"><label for="es_scoreLine26">26年复试线</label><input id="es_scoreLine26" type="number" value="${escapeHtml(sch.scoreLine26)}" /></div>
          <div class="field"><label for="es_ratio">报录比</label><input id="es_ratio" value="${escapeHtml(sch.ratio)}" /></div>
          <div class="field full"><label for="es_scoreHistory">近三年复试线趋势</label><input id="es_scoreHistory" value="${escapeHtml(sch.scoreHistory)}" /></div>
          <div class="field">
            <label for="es_difficulty">难易度评估</label>
            <select id="es_difficulty">
              ${["冲刺", "稳妥", "保底"].map((o) => `<option value="${o}" ${sch.difficulty === o ? "selected" : ""}>${o}</option>`).join("")}
            </select>
          </div>
          <div class="field"><label for="es_policy">一志愿与给分评价</label><input id="es_policy" value="${escapeHtml(sch.firstChoicePolicy)}" /></div>
          <div class="field full"><label for="es_books">参考书目</label><input id="es_books" value="${escapeHtml(sch.books)}" /></div>
          <div class="field full"><label for="es_retest">复试占比与考察重点</label><input id="es_retest" value="${escapeHtml(sch.retestWeight)}" /></div>
          <div class="field full"><label for="es_note">内部择校建议与避坑说明</label><textarea id="es_note">${escapeHtml(sch.internalNote)}</textarea></div>
        </div>
      </section>

      <section class="profile-section">
        <div class="section-head">
          <h3 class="section-title">当前意向 / 目标该校的学员</h3>
          <span class="section-badge tabular">${matched.length} 人</span>
        </div>
        <div class="log-list">
          ${
            matched.length === 0
              ? `<div class="log-item" style="color:var(--text-muted)">暂无在册学员锁定该校</div>`
              : matched
                  .map(
                    (s) => `
                <div class="log-item" style="display:flex;align-items:center;justify-content:space-between;cursor:pointer" data-jump-stu="${s.id}">
                  <div>
                    <strong>${escapeHtml(displayName(s.consult.name))}</strong>
                    <span class="student-no" style="margin-left:6px">${escapeHtml(s.studentNo)}</span>
                    <span style="margin-left:8px;color:var(--text-muted)">${escapeHtml(s.onboarding.targetSchool)}</span>
                  </div>
                  <span style="color:var(--accent);font-size:12px">查看档案 →</span>
                </div>`
                  )
                  .join("")
          }
        </div>
      </section>
    `;
    footerEl.innerHTML = `
      <button type="button" class="btn btn-secondary" id="btnCloseSchoolFoot">关闭</button>
      <button type="button" class="btn btn-primary" id="btnSaveSchool">保存院校信息</button>
    `;
    document.getElementById("btnCloseDrawer").addEventListener("click", closeDrawer);
    document.getElementById("btnCloseSchoolFoot").addEventListener("click", closeDrawer);
    document.getElementById("btnSaveSchool").addEventListener("click", () => {
      sch.subjects = document.getElementById("es_subjects").value.trim();
      sch.scoreLine26 = Number(document.getElementById("es_scoreLine26").value) || sch.scoreLine26;
      sch.ratio = document.getElementById("es_ratio").value.trim();
      sch.scoreHistory = document.getElementById("es_scoreHistory").value.trim();
      sch.difficulty = document.getElementById("es_difficulty").value;
      sch.firstChoicePolicy = document.getElementById("es_policy").value.trim();
      sch.books = document.getElementById("es_books").value.trim();
      sch.retestWeight = document.getElementById("es_retest").value.trim();
      sch.internalNote = document.getElementById("es_note").value.trim();
      saveData();
      renderApp();
      showToast(`已更新「${sch.name}」院校档案`);
    });
    bodyEl.querySelectorAll("[data-jump-stu]").forEach((el) => {
      el.addEventListener("click", () => openProfileDrawer(el.dataset.jumpStu));
    });
    bodyEl.querySelectorAll("[data-jump-his]").forEach((el) => {
      el.addEventListener("click", () => openHistoryStudentDrawer(el.dataset.jumpHis));
    });
    return;
  }

  if (ui.drawerMode === "create") {
    const nextNo = generateNextStudentNo();
    headerEl.innerHTML = `
      <div class="drawer-top-row">
        <div>
          <h2 class="drawer-title">录入新学生 · 1 咨询缴费</h2>
          <p class="drawer-subtitle">自动分配学号 ${escapeHtml(nextNo)}，保存后进入「1 咨询缴费」环节</p>
        </div>
        <button type="button" class="icon-btn ghost" id="btnCloseDrawer" aria-label="关闭">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>
        </button>
      </div>
    `;
    bodyEl.innerHTML = `
      <form id="createStudentForm" class="profile-section" style="border-bottom:none">
        <div class="section-head">
          <h3 class="section-title"><span class="stage-index s1">1</span> 学生基本信息与缴费</h3>
        </div>
        <div class="form-grid">
          <div class="field">
            <label for="c_studentNo">学号</label>
            <input id="c_studentNo" value="${escapeHtml(nextNo)}" />
          </div>
          <div class="field">
            <label for="c_name">学生姓名 *</label>
            <input id="c_name" required placeholder="例如：李明轩" />
          </div>
          <div class="field full">
            <label for="c_school">本科学校 *</label>
            <input id="c_school" required placeholder="例如：中山大学 · 物理学院" />
          </div>
          <div class="field">
            <label for="c_amount">缴费金额（元）*</label>
            <input id="c_amount" type="number" min="0" step="100" value="19800" required />
          </div>
          <div class="field">
            <label for="c_payStatus">缴费状态</label>
            <select id="c_payStatus">
              <option value="已全款">已全款</option>
              <option value="已付定金">已付定金</option>
              <option value="待付款">待付款</option>
            </select>
          </div>
          <div class="field">
            <label for="c_packageName">报名班型</label>
            <input id="c_packageName" value="27考研全程一对一VIP" />
          </div>
          <div class="field">
            <label for="c_payDate">缴费日期</label>
            <input id="c_payDate" type="date" value="${TODAY_STR}" />
          </div>
          <div class="field">
            <label for="c_channel">来源渠道</label>
            <select id="c_channel">
              ${CHANNELS.map((c) => `<option value="${c}">${c}</option>`).join("")}
            </select>
          </div>
          <div class="field">
            <label for="c_referrer">介绍人</label>
            <input id="c_referrer" placeholder="无则留空" />
          </div>
          <div class="field full">
            <label for="c_note">咨询备注</label>
            <textarea id="c_note" placeholder="记录学生本科基础、意向院校等..."></textarea>
          </div>
        </div>
      </form>
    `;
    footerEl.innerHTML = `
      <button type="button" class="btn btn-secondary" id="btnCancelCreate">取消</button>
      <button type="button" class="btn btn-primary" id="btnSubmitCreate">保存并加入「1 咨询缴费」</button>
    `;
    document.getElementById("btnCloseDrawer").addEventListener("click", closeDrawer);
    document.getElementById("btnCancelCreate").addEventListener("click", closeDrawer);
    document.getElementById("btnSubmitCreate").addEventListener("click", handleCreateStudent);
    return;
  }

  const s = appData.students.find((item) => item.id === ui.selectedStudentId);
  if (!s) return;
  const targetTitle = s.onboarding.targetSchool ? ` → 目标：${s.onboarding.targetSchool}` : "";

  headerEl.innerHTML = `
    <div class="drawer-top-row">
      <div>
        <h2 class="drawer-title">${escapeHtml(displayName(s.consult.name))} <span class="student-no" style="font-size:14px;margin-left:6px">${escapeHtml(s.studentNo)}</span></h2>
        <p class="drawer-subtitle">${escapeHtml(s.consult.school)}${escapeHtml(targetTitle)}</p>
      </div>
      <button type="button" class="icon-btn ghost" id="btnCloseDrawer" aria-label="关闭档案">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>
      </button>
    </div>
    <div class="stepper">
      ${STAGES.map((st) => {
        const cls = s.stage === st.id ? "current" : s.stage > st.id ? "completed" : "";
        return `
          <button type="button" class="step-btn ${cls}" data-scroll-stage="${st.id}">
            <span class="step-num">${s.stage > st.id ? "✓" : st.id}</span>
            <span class="step-text">
              <span>${st.name}</span>
              <span class="step-days">${getStepShortDays(s, st.id)}</span>
            </span>
          </button>
        `;
      }).join("")}
    </div>
  `;

  bodyEl.innerHTML = `
    <section class="profile-section" id="sec-stage-1">
      <div class="section-head">
        <h3 class="section-title"><span class="stage-index s1">1</span> 咨询缴费（学生基本信息）</h3>
        <span class="section-badge tabular">${getStageDurationText(s, 1)}</span>
      </div>
      <div class="form-grid">
        <div class="field">
          <label for="f_studentNo">学号</label>
          <input id="f_studentNo" value="${escapeHtml(s.studentNo)}" />
        </div>
        <div class="field">
          <label for="f_name">学生姓名</label>
          <input id="f_name" value="${escapeHtml(s.consult.name)}" />
        </div>
        <div class="field full">
          <label for="f_school">本科学校</label>
          <input id="f_school" value="${escapeHtml(s.consult.school)}" />
        </div>
        <div class="field">
          <label for="f_amount">缴费金额（元）</label>
          <input id="f_amount" type="number" value="${escapeHtml(s.consult.amount)}" />
        </div>
        <div class="field">
          <label for="f_payStatus">缴费状态</label>
          <select id="f_payStatus">
            ${["已全款", "已付定金", "待付款"].map((o) => `<option value="${o}" ${s.consult.payStatus === o ? "selected" : ""}>${o}</option>`).join("")}
          </select>
        </div>
        <div class="field">
          <label for="f_packageName">报名班型</label>
          <input id="f_packageName" value="${escapeHtml(s.consult.packageName)}" />
        </div>
        <div class="field">
          <label for="f_payDate">缴费日期</label>
          <input id="f_payDate" type="date" value="${escapeHtml(s.consult.payDate)}" />
        </div>
        <div class="field">
          <label for="f_channel">来源渠道</label>
          <select id="f_channel">
            ${CHANNELS.map((c) => `<option value="${c}" ${s.consult.channel === c ? "selected" : ""}>${c}</option>`).join("")}
          </select>
        </div>
        <div class="field">
          <label for="f_referrer">介绍人</label>
          <input id="f_referrer" value="${escapeHtml(s.consult.referrer)}" placeholder="无" />
        </div>
        <div class="field full">
          <label for="f_note">咨询备注</label>
          <textarea id="f_note">${escapeHtml(s.consult.note)}</textarea>
        </div>
      </div>
    </section>

    <section class="profile-section" id="sec-stage-2">
      <div class="section-head">
        <h3 class="section-title"><span class="stage-index s2">2</span> 建群（择校 · 课程开通 · 快递物料）</h3>
        <span class="section-badge tabular">${getStageDurationText(s, 2)} · ${getOnboardingDoneCount(s)}/3 项</span>
      </div>
      <div class="sub-module">
        <div class="sub-module-head"><span class="sub-module-title">专属微信群</span></div>
        <div class="form-grid">
          <div class="field">
            <label for="f_groupCreated">建群状态</label>
            <select id="f_groupCreated">
              <option value="false" ${!s.onboarding.groupCreated ? "selected" : ""}>待建群</option>
              <option value="true" ${s.onboarding.groupCreated ? "selected" : ""}>已建专属群</option>
            </select>
          </div>
          <div class="field">
            <label for="f_groupName">群名称</label>
            <input id="f_groupName" value="${escapeHtml(s.onboarding.groupName)}" placeholder="例如：PF27001 姓名-目标院校27" />
          </div>
        </div>
      </div>
      <div class="sub-module">
        <div class="sub-module-head"><span class="sub-module-title">择校</span></div>
        <div class="form-grid">
          <div class="field">
            <label for="f_schoolSelectStatus">择校状态</label>
            <select id="f_schoolSelectStatus">
              ${["未开始", "择校评估中", "已定校"].map((o) => `<option value="${o}" ${s.onboarding.schoolSelectStatus === o ? "selected" : ""}>${o}</option>`).join("")}
            </select>
          </div>
          <div class="field">
            <label for="f_targetSchool">目标院校与专业（联动择校库）</label>
            <input id="f_targetSchool" list="schoolOptionsList" value="${escapeHtml(s.onboarding.targetSchool)}" placeholder="选择或输入目标院校" />
            <datalist id="schoolOptionsList">
              ${(appData.schools || []).map((sch) => `<option value="${escapeHtml(sch.name)} · ${escapeHtml(sch.majorCode.replace(/^\d+\s*/, ""))}"></option>`).join("")}
            </datalist>
          </div>
          <div class="field full">
            <label for="f_schoolSelectNote">择校说明</label>
            <input id="f_schoolSelectNote" value="${escapeHtml(s.onboarding.schoolSelectNote)}" />
          </div>
        </div>
      </div>
      <div class="sub-module">
        <div class="sub-module-head"><span class="sub-module-title">课程开通</span></div>
        <div class="form-grid">
          <div class="field">
            <label for="f_courseStatus">开通状态</label>
            <select id="f_courseStatus">
              ${["待开通", "已开通"].map((o) => `<option value="${o}" ${s.onboarding.courseStatus === o ? "selected" : ""}>${o}</option>`).join("")}
            </select>
          </div>
          <div class="field">
            <label for="f_courseDetail">开通课程包 / 账号备注</label>
            <input id="f_courseDetail" value="${escapeHtml(s.onboarding.courseDetail)}" />
          </div>
        </div>
      </div>
      <div class="sub-module">
        <div class="sub-module-head"><span class="sub-module-title">快递物料</span></div>
        <div class="form-grid">
          <div class="field">
            <label for="f_expressStatus">快递状态</label>
            <select id="f_expressStatus">
              ${["待寄出", "已寄出", "已签收"].map((o) => `<option value="${o}" ${s.onboarding.expressStatus === o ? "selected" : ""}>${o}</option>`).join("")}
            </select>
          </div>
          <div class="field">
            <label for="f_expressTracking">快递单号</label>
            <input id="f_expressTracking" value="${escapeHtml(s.onboarding.expressTracking)}" />
          </div>
          <div class="field full">
            <label for="f_expressItems">物料清单</label>
            <input id="f_expressItems" value="${escapeHtml(s.onboarding.expressItems)}" />
          </div>
        </div>
      </div>
    </section>

    <section class="profile-section" id="sec-stage-3">
      <div class="section-head">
        <h3 class="section-title"><span class="stage-index s3">3</span> 服务（学习规划 · 答疑）</h3>
        <span class="section-badge tabular">${getStageDurationText(s, 3)}</span>
      </div>
      <div class="sub-module">
        <div class="sub-module-head"><span class="sub-module-title">学习规划</span></div>
        <div class="form-grid">
          <div class="field">
            <label for="f_planner">规划老师（联动教师库）</label>
            <input id="f_planner" list="activeTeacherList" value="${escapeHtml(s.service.planner)}" />
            <datalist id="activeTeacherList">
              ${(appData.teachers || []).filter((x) => x.status === "在岗").map((x) => `<option value="${escapeHtml(x.name)}">${escapeHtml(x.role)}</option>`).join("")}
            </datalist>
          </div>
          <div class="field">
            <label for="f_planStatus">规划状态</label>
            <select id="f_planStatus">
              ${["待制定", "正常推进", "需调整"].map((o) => `<option value="${o}" ${s.service.planStatus === o ? "selected" : ""}>${o}</option>`).join("")}
            </select>
          </div>
          <div class="field full">
            <label for="f_planStage">当前复习阶段</label>
            <input id="f_planStage" value="${escapeHtml(s.service.planStage)}" />
          </div>
        </div>
        <div class="log-list">
          ${
            s.service.planLogs.length === 0
              ? `<div class="log-item" style="color:var(--text-muted)">暂无学习规划记录</div>`
              : s.service.planLogs.map((l) => `<div class="log-item"><div class="log-meta"><span>学习规划</span><span class="tabular">${escapeHtml(l.time)}</span></div><div>${escapeHtml(l.text)}</div></div>`).join("")
          }
        </div>
        <div class="inline-add">
          <input id="newPlanLogInput" placeholder="新增一条学习规划跟进记录..." />
          <button type="button" class="btn btn-secondary btn-sm" id="btnAddPlanLog">添加记录</button>
        </div>
      </div>

      <div class="sub-module">
        <div class="sub-module-head"><span class="sub-module-title">答疑</span></div>
        <div class="form-grid">
          <div class="field">
            <label for="f_tutor">答疑老师（联动教师库）</label>
            <input id="f_tutor" list="activeTeacherList" value="${escapeHtml(s.service.tutor)}" />
          </div>
          <div class="field">
            <label for="f_qaStatus">当前答疑状态</label>
            <select id="f_qaStatus">
              ${["未开始", "正常", "已闭环", "待回复", "超时待回复"].map((o) => `<option value="${o}" ${s.service.qaStatus === o ? "selected" : ""}>${o}</option>`).join("")}
            </select>
          </div>
        </div>
        <div class="log-list">
          ${
            s.service.qaLogs.length === 0
              ? `<div class="log-item" style="color:var(--text-muted)">暂无答疑记录</div>`
              : s.service.qaLogs.map((l) => `<div class="log-item"><div class="log-meta"><span>答疑动态</span><span class="tabular">${escapeHtml(l.time)}</span></div><div>${escapeHtml(l.text)}</div></div>`).join("")
          }
        </div>
        <div class="inline-add">
          <input id="newQaLogInput" placeholder="记录一条答疑问题或老师回复..." />
          <button type="button" class="btn btn-secondary btn-sm" id="btnAddQaLog">添加答疑</button>
        </div>
      </div>
    </section>
  `;

  const archivedHis = getArchivedHistoryForStudent(s.studentNo);
  const nextStageBtn =
    s.stage === 1
      ? `<button type="button" class="btn btn-primary" id="btnNextStage">推进到「2 建群」</button>`
      : s.stage === 2
      ? `<button type="button" class="btn btn-primary" id="btnNextStage">推进到「3 服务」</button>`
      : archivedHis
      ? `<button type="button" class="btn btn-secondary" id="btnViewArchived">已归档成果（查看）</button>`
      : `<button type="button" class="btn btn-primary" id="btnArchiveOutcome">录入录取结果 → 学生库</button>`;

  footerEl.innerHTML = `
    <button type="button" class="btn btn-secondary" id="btnSaveProfile">保存档案修改</button>
    <div style="display:flex;gap:8px">${nextStageBtn}</div>
  `;

  document.getElementById("btnCloseDrawer").addEventListener("click", closeDrawer);
  headerEl.querySelectorAll("[data-scroll-stage]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = document.getElementById(`sec-stage-${btn.dataset.scrollStage}`);
      if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  });

  document.getElementById("btnSaveProfile").addEventListener("click", () => {
    if (!uniqueStudentNo("f_studentNo", s)) return;
    applyDrawerChangesToStudent(s);
    saveData();
    renderApp();
    renderDrawer();
    showToast(`已保存 ${s.studentNo}（${displayName(s.consult.name)}）档案`);
  });

  const btnNext = document.getElementById("btnNextStage");
  if (btnNext) {
    btnNext.addEventListener("click", () => {
      if (!uniqueStudentNo("f_studentNo", s)) return;
      applyDrawerChangesToStudent(s);
      if (s.stageTimeline[s.stage]) s.stageTimeline[s.stage].days = getStageDays(s, s.stage);
      s.stage = Math.min(3, s.stage + 1);
      if (!s.stageTimeline[s.stage]) s.stageTimeline[s.stage] = { entered: TODAY_STR, days: 0 };
      saveData();
      renderApp();
      renderDrawer();
      showToast(`${s.studentNo} 已推进至「${s.stage} ${STAGES[s.stage - 1].name}」`);
    });
  }

  const btnArchive = document.getElementById("btnArchiveOutcome");
  if (btnArchive) {
    btnArchive.addEventListener("click", async () => {
      if (!uniqueStudentNo("f_studentNo", s)) return;
      applyDrawerChangesToStudent(s);
      if (!await saveData()) return;
      openCreateHistoryDrawer(s.id);
    });
  }

  const btnViewArch = document.getElementById("btnViewArchived");
  if (btnViewArch && archivedHis) {
    btnViewArch.addEventListener("click", () => openHistoryStudentDrawer(archivedHis.id));
  }

  document.getElementById("btnAddPlanLog").addEventListener("click", () => {
    const inp = document.getElementById("newPlanLogInput");
    if (!inp.value.trim()) return;
    if (!uniqueStudentNo("f_studentNo", s)) return;
    applyDrawerChangesToStudent(s);
    s.service.planLogs.unshift({ time: "刚刚", text: inp.value.trim() });
    saveData();
    renderApp();
    renderDrawer();
    showToast("已添加学习规划记录");
  });

  document.getElementById("btnAddQaLog").addEventListener("click", () => {
    const inp = document.getElementById("newQaLogInput");
    if (!inp.value.trim()) return;
    if (!uniqueStudentNo("f_studentNo", s)) return;
    applyDrawerChangesToStudent(s);
    s.service.qaLogs.unshift({ time: "刚刚", text: inp.value.trim() });
    saveData();
    renderApp();
    renderDrawer();
    showToast("已添加答疑记录");
  });
}

function applyDrawerChangesToStudent(s) {
  s.studentNo = document.getElementById("f_studentNo").value.trim() || s.studentNo;
  s.consult.name = document.getElementById("f_name").value.trim() || s.consult.name;
  s.consult.school = document.getElementById("f_school").value.trim();
  s.consult.amount = Number(document.getElementById("f_amount").value) || 0;
  s.consult.payStatus = document.getElementById("f_payStatus").value;
  s.consult.packageName = document.getElementById("f_packageName").value.trim();
  s.consult.payDate = document.getElementById("f_payDate").value;
  s.consult.channel = document.getElementById("f_channel").value;
  s.consult.referrer = document.getElementById("f_referrer").value.trim();
  s.consult.note = document.getElementById("f_note").value.trim();

  s.onboarding.groupCreated = document.getElementById("f_groupCreated").value === "true";
  s.onboarding.groupName = document.getElementById("f_groupName").value.trim();
  s.onboarding.schoolSelectStatus = document.getElementById("f_schoolSelectStatus").value;
  s.onboarding.targetSchool = document.getElementById("f_targetSchool").value.trim();
  s.onboarding.schoolSelectNote = document.getElementById("f_schoolSelectNote").value.trim();
  s.onboarding.courseStatus = document.getElementById("f_courseStatus").value;
  s.onboarding.courseDetail = document.getElementById("f_courseDetail").value.trim();
  s.onboarding.expressStatus = document.getElementById("f_expressStatus").value;
  s.onboarding.expressTracking = document.getElementById("f_expressTracking").value.trim();
  s.onboarding.expressItems = document.getElementById("f_expressItems").value.trim();

  s.service.planner = document.getElementById("f_planner").value.trim();
  s.service.planStatus = document.getElementById("f_planStatus").value;
  s.service.planStage = document.getElementById("f_planStage").value.trim();
  s.service.tutor = document.getElementById("f_tutor").value.trim();
  s.service.qaStatus = document.getElementById("f_qaStatus").value;
  if (s.service.qaStatus === "已闭环" || s.service.qaStatus === "正常") s.service.qaPendingMinutes = 0;
  s.updatedAt = "刚刚";
}

function handleCreateStudent() {
  if (!uniqueStudentNo("c_studentNo")) return;
  if (
    !validateRequiredFields([
      { id: "c_name", msg: "请输入学生姓名" },
      { id: "c_school", msg: "请输入本科学校" }
    ])
  ) {
    return;
  }
  const name = document.getElementById("c_name").value.trim();
  const school = document.getElementById("c_school").value.trim();
  const newStudent = {
    id: "stu-" + Date.now(),
    studentNo: document.getElementById("c_studentNo").value.trim() || generateNextStudentNo(),
    stage: 1,
    updatedAt: "刚刚",
    stageTimeline: { 1: { entered: TODAY_STR, days: 0 }, 2: null, 3: null },
    consult: {
      name,
      school,
      amount: Number(document.getElementById("c_amount").value) || 0,
      payStatus: document.getElementById("c_payStatus").value,
      packageName: document.getElementById("c_packageName").value.trim() || "27考研全程一对一VIP",
      payDate: document.getElementById("c_payDate").value,
      channel: document.getElementById("c_channel").value,
      referrer: document.getElementById("c_referrer").value.trim() || "无",
      note: document.getElementById("c_note").value.trim()
    },
    onboarding: {
      groupCreated: false,
      groupName: "",
      schoolSelectStatus: "未开始",
      targetSchool: "",
      schoolSelectNote: "",
      courseStatus: "待开通",
      courseDetail: "",
      expressStatus: "待寄出",
      expressTracking: "",
      expressItems: ""
    },
    service: {
      planner: "待分配",
      planStatus: "待制定",
      planStage: "未启动",
      planLogs: [],
      tutor: "待分配",
      qaStatus: "未开始",
      qaPendingMinutes: 0,
      qaLogs: [],
      chatMessages: []
    }
  };
  appData.students.unshift(newStudent);
  saveData();
  ui.nav = "board";
  openProfileDrawer(newStudent.id);
  showToast(`已录入 ${newStudent.studentNo}（${name}），进入「1 咨询缴费」`);
}

/* ---------- Global Topbar & Sidebar Events ---------- */

function closeMobileSidebar() {
  const sb = document.getElementById("sidebar");
  const bd = document.getElementById("sidebarBackdrop");
  const btn = document.getElementById("btnMenuToggle");
  if (sb) sb.classList.remove("mobile-open");
  if (bd) {
    bd.classList.remove("mobile-open");
    bd.hidden = true;
  }
  if (btn) btn.setAttribute("aria-expanded", "false");
}

document.getElementById("btnMenuToggle").addEventListener("click", () => {
  const sb = document.getElementById("sidebar");
  const bd = document.getElementById("sidebarBackdrop");
  const btn = document.getElementById("btnMenuToggle");
  const open = !sb.classList.contains("mobile-open");
  sb.classList.toggle("mobile-open", open);
  bd.hidden = !open;
  bd.classList.toggle("mobile-open", open);
  btn.setAttribute("aria-expanded", String(open));
});

document.getElementById("sidebarBackdrop").addEventListener("click", closeMobileSidebar);

document.querySelectorAll("#sidebarNav .nav-item").forEach((btn) => {
  btn.addEventListener("click", () => {
    ui.nav = btn.dataset.nav;
    closeMobileSidebar();
    renderApp();
  });
});

document.getElementById("btnPiiToggle").addEventListener("click", () => {
  appData.piiMasked = !appData.piiMasked;
  saveData();
  renderApp();
  if (document.getElementById("profileDrawer").classList.contains("open")) renderDrawer();
  showToast(appData.piiMasked ? "已开启 PII 隐私脱敏模式" : "已关闭 PII 隐私脱敏模式");
});

document.getElementById("btnSimQuestion").addEventListener("click", () => {
  const groups = getManagedGroups();
  if (groups.length === 0) return;
  const pick = groups.find((s) => s.service.qaStatus === "已闭环") || groups[0];
  injectStudentQuestion(pick.id, "老师，刚刚做真题遇到一道变分法求基态能量的试探波函数题，参数求导后化简卡住了，能指点一下吗？", 12);
});

document.getElementById("btnAddStudent").addEventListener("click", openCreateDrawer);

document.getElementById("btnResetDemo").addEventListener("click", async () => {
  if (!window.confirm("确定要重置为初始演示数据吗？当前所有数据库修改将被清空。")) return;
  try {
    const res = await fetch("/api/reset", { method: "POST" });
    if (res.ok) {
      const data = await res.json();
      if (data.state) appData = data.state;
      closeDrawer();
      renderApp();
      showToast("已重置 SQLite 数据库为初始演示数据");
      return;
    }
  } catch (e) {}
  showToast("重置失败，请刷新核对");
});

document.getElementById("drawerBackdrop").addEventListener("click", closeDrawer);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeDrawer();
});

async function bootstrapApp() {
  try {
    const [stateRes, sopsRes] = await Promise.all([
      fetch("/api/state"),
      fetch("/api/sops").catch(() => null)
    ]);
    if (stateRes && stateRes.ok) {
      const serverState = await stateRes.json();
      if (serverState && Array.isArray(serverState.students)) {
        appData = serverState;
        _backendOnline = true;
      }
    }
    if (sopsRes && sopsRes.ok) {
      const sopsData = await sopsRes.json();
      const meta = document.getElementById("sidebarNodeMeta");
      if (meta && typeof sopsData.count === "number") {
        meta.textContent = `SQLite 已持久化 · 同步 ${sopsData.count} 份 SOP`;
      }
    }
  } catch (e) {
    _backendOnline = false;
  }
  renderApp();
}

bootstrapApp();
