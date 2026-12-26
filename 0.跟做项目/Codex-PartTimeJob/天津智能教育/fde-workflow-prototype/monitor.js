"use strict";
const $ = id => document.getElementById(id);
const labels = {pending:"待处理", overdue:"已超时", review:"待核", done:"已完成", archived:"已归档"};
const kinds = {first:"群首响", plan:"学习计划", call:"咨询回访", setup:"建群核对", human:"人工核查",risk:"督学干预"};
const eventNames = {question:"学生提问", teacher_reply:"老师首响", teacher_nonanswer:"老师消息·非答案", other:"其他"};
const esc = v => String(v).replace(/[&<>"']/g, ch => `&#${ch.charCodeAt(0)};`);
const time = t => new Date(t*1000).toLocaleTimeString("zh-CN", {hour12:false});
const badge = (type, text) => `<span class="badge ${type}">${esc(text)}</span>`;
const button = (action, id, text) => `<button data-action="${action}" data-id="${esc(id)}">${text}</button>`;
const modal = document.querySelector("dialog");
let key = "", data, group = "A", filter = "all", timer, notice, submit, busy = false;
const pages = {people:0, messages:0, tasks:0};
let detail, serial=0;
function pager(id, name, more) {
  const n = pages[name];
  show(id, (n ? button("back",name,"上一页"):"") + (n||more ? `第 ${n+1} 页`:"") +
    (more ? button("next",name,"下一页"):""));
}

function toast(message) {
  $("notice").textContent = message;
  $("notice").hidden = false;
  clearTimeout(notice);
  notice = setTimeout(() => $("notice").hidden = true, 3600);
}

async function api(path, method="GET", body) {
  const res = await fetch("/api/" + path, {
    method, headers: {"Authorization":"Bearer " + key, "Content-Type":"application/json"},
    body: JSON.stringify(body), cache:"no-store"
  });
  if (!res.ok) throw Error((await res.json().catch(()=>({}))).detail || "连接失败");
  return res.json();
}

function show(id, html) {
  const el = $(id);
  if (el.innerHTML !== html && !el.contains(document.activeElement)) el.innerHTML = html;
}

function render() {
  const {now, runtime:r, people, tasks, teachers, batches, inbox} = data;
  const admin = data.role === "admin";
  $("totals").textContent=`咨询 ${data.stages[1]||0} · 建群 ${data.stages[2]||0} · 服务 ${data.stages[3]||0} · 归档 ${data.stages[4]||0} ｜ 首响超时 ${data.sla.overdue||0} · 历史逾期 ${data.late}`;
  pager("pages","people",(pages.people+1)*6<data.total);
  pager("taskPages","tasks",data.more_tasks);
  pager("messagePages","messages",detail?.more);
  const live = !r.paused && r.beat && now-r.beat <= 20;
  $("add").hidden = $("approval").hidden = !admin;
  $("health").innerHTML = badge(live ? "ok":"review", r.paused ? "来源停用 · 待核" :
    live ? `CLI 心跳 ${now-r.beat}s 前` : "心跳中断") +
    `<small>首响阈值 ${r.sla}s · 最近巡检 ${time(r.scanned)}</small>`;
  show("groups", people.map(p => {
    const chat = !!p.bound;
    const status = p.archived ? badge("archived","已归档") : !chat ? badge("pending","建群前") :
      p.complete ? badge("ok","已对账") : badge("review","待核");
    const control = admin && !p.archived ? button("handover",p.gid,"交接") + button("archive",p.gid,"归档") : "";
    return `<article class="${p.gid===group?"selected":""}">
      <div class="line"><div class="name"><span class="initial">${p.gid}</span>
      <div><h3>${esc(p.name)} · ${["","咨询","建群","服务","归档"][p.stage]}</h3><small>${esc(p.student)} · ${esc(teachers[p.owner]||p.owner)} · ${Math.floor(p.duration/86400)} 天</small></div></div>${status}</div>
      <div class="meta">${chat ? `已收 ${p.count} / 水位 ${p.cursor??"未报"} · ${p.through?time(p.through):"等待对账"}`:"仅人工登记 · 未采集私聊"}</div>
      <div class="actions">${chat?button("select",p.gid,"群记录"):""}${control}${admin&&(p.paused||p.stopped)?button("resume",p.gid,p.stopped?"核对来源":"核对群"):""}</div></article>`;
  }).join(""));
  const tabs = {all:"全部",overdue:"超时",review:"待核",pending:"待办",done:"已完成"};
  show("tabs", Object.entries(tabs).map(([id,name]) =>
    `<button data-action="tab" data-id="${id}" class="${filter===id?"active":""}">${name} ${tasks.filter(t=>id==="all"||t.status===id).length}</button>`).join(""));
  show("queue", tasks.filter(t=>filter==="all"||t.status===filter).map(t => {
    const p = people.find(x=>x.gid===t.gid);
    const clock = t.status==="pending" ? ` · 剩余 ${Math.max(0,t.due-now)}s` :
      t.status==="overdue" ? ` · 超时 ${Math.max(0,now-t.due)}s` : "";
    const action = t.kind === "first" ? button("select",p.gid,"查看群记录") :
      admin && t.kind!=="setup" && ["pending","overdue","review"].includes(t.status) ? button("finish",t.id,t.kind==="call"?"记录回访":"提交凭证") : "";
    return `<article class="task"><div>${badge(t.status, labels[t.status])}　${kinds[t.kind]} · ${esc(p.name)} · ${esc(teachers[t.responsible]||t.responsible||"归档")}${t.late?" · 曾超时":""}
      <h3>${esc(t.title)}</h3><small>截止 ${new Date(t.due*1000).toLocaleString("zh-CN",{hour12:false})}${clock} · #${t.id}${t.delivered?" · 本地已收":""}</small>
      ${t.evidence?`<p>${t.kind==="first"?"首响消息":"完成凭证"}：${esc(t.evidence)}</p>`:""}</div>${action}</article>`;
  }).join("") || '<div class="empty">暂无此类待办</div>');
  const p = people.find(x=>x.gid===group);
  show("messages", !detail ? "暂无绑定群" : `<h3>${p.gid} 群 · ${esc(p.name)}</h3><p>${esc(detail.summary)} ${esc(detail.negative.join(" · "))}</p>` + (detail.events.map(e =>
    `<div class="message"><small>${time(e.event_ts)} · ${esc(teachers[e.sender_id] || p.name)} · ${esc(eventNames[e.event] || e.event)} · #${e.cursor}</small><p>${esc(e.text)}</p></div>`
  ).join("") || "暂无消息"));
  show("batches", batches.map(b=>`<article>
    <h3>${esc(teachers[b.owner]||b.owner)} · ${b.ids.length} 单</h3><pre>${esc(b.content)}</pre>
    ${button(b.ticket?"deliver":"approve",b.version,b.ticket?"投递到本地收件箱":"审核预览")}</article>`
  ).join("") || '<div class="empty">暂无可催办任务</div>');
  $("count").textContent = `本地收件箱 · ${inbox.length}`;
  show("inbox",inbox.map(i=>`<p>${time(i.received)} · ${esc(teachers[i.owner]||i.owner)}</p><pre>${esc(i.content)}</pre>`).join(""));
}

async function refresh() {
  clearTimeout(timer);
  const token = ++serial;
  try {
    const state = await api(`state?page=${pages.people}&task_page=${pages.tasks}`);
    if(token!==serial) return;
    const selected = state.people.find(p=>p.gid===group && p.bound)||state.people.find(p=>p.bound);
    const chat = selected ? await api(`people/${selected.gid}?page=${pages.messages}`) : null;
    if(token!==serial) return;
    group=selected?.gid;
    detail=chat;
    data=state;
    $("login").hidden = true;
    $("desk").hidden = $("exit").hidden = false;
    render();
  } catch (e) {
    $("health").textContent = "连接中断 · 数据暂停更新";
    if (!data) return toast(e.message);
  }
  timer = setTimeout(refresh, 1200);
}
$("login").onsubmit = e => {
  e.preventDefault();
  key = $("password").value;
  $("password").value = "";
  refresh();
};
$("exit").onclick = () => location.reload();
$("cancel").onclick = () => modal.close();
function edit(title, html, callback) {
  $("caption").textContent = title;
  $("fields").innerHTML = html;
  submit = callback;
  modal.showModal();
}
$("edit").onsubmit = async e => {
  e.preventDefault();
  if (busy) return;
  busy = true;
  try {
    await submit(Object.fromEntries(new FormData(e.target)));
    $("notice").hidden = true;
  } catch (err) { toast(err.message); }
  finally {
    busy = false;
    modal.close();
    await refresh();
  }
};
$("add").onclick = () => {
  const choices = data.people.filter(p=>!p.archived);
  if (!choices.length) return toast("无可选学员");
  edit("登记待办", `<label>对象<select name="gid">${choices.map(p=>
    `<option value="${p.gid}">${esc(p.name)} · ${p.bound?"学习计划":"咨询回访"}</option>`).join("")}</select></label>
    <label>跟进事项<input required name="title" maxlength="80"></label>
    <label>距截止（秒）<input type="number" required min="1" name="seconds" value="120"></label>`,
    x=>api(`people/${x.gid}/tasks`,"POST",{title:x.title,seconds:Number(x.seconds),
      version:choices.find(p=>p.gid===x.gid).version,kind:choices.find(p=>p.gid===x.gid).bound?"plan":"call"}));
};
$("desk").onclick = e => {
  const {action,id} = e.target.dataset;
  if (!action) return;
  e.target.blur();
  if (action==="tab") { filter=id; return render(); }
  if (action==="next"||action==="back") {
    pages[id]+=action==="next"?1:-1;
    if(id==="people") pages.tasks=pages.messages=0;
    return refresh();
  }
  if(action==="resume") {
    const p=data.people.find(x=>x.gid===id);
    return edit(p.stopped?"恢复采集来源":"恢复群采集",'<label>核对凭证<input required name="evidence" maxlength="160"></label>',
      x=>api("resume","POST",{...x,source:p.source,gid:p.stopped?null:id}));
  }
  if (action==="select") {
    group=id;
    pages.messages=0;
    refresh();
    $("messages").scrollIntoView({block:"nearest"});
    return;
  }
  if (action==="finish") {
    const t = data.tasks.find(t=>t.id===id);
    if (!t) return refresh();
    edit(t.kind==="call"?"记录回访":"完成学习计划",
      `<label>${t.kind==="call"?"回访结果":"完成凭证"}<input name="evidence" required maxlength="160"></label>`,
      x=>api(`tasks/${id}`,"PATCH",{...x,version:t.version,kind:t.kind}));
  } else if (["handover","archive"].includes(action)) {
    const p = data.people.find(p=>p.gid===id);
    const options=Object.entries(data.teachers).filter(([k])=>k!==p.owner).map(([k,v])=>`<option value="${esc(k)}">${esc(v)}</option>`).join("");
    edit(action==="handover"?`交接${p.name}`:`归档${p.name}`,
      (action==="handover"?`<label>接替教师<select required name="owner">${options}</select></label>`:"")+
      "<p>关联的旧审批将失效。</p>",x=>api(`people/${id}`,"PATCH",{action,version:p.version,owner:x.owner||null}));
  } else {
    const b = data.batches.find(b=>b.version===id);
    if (!b) return refresh();
    const {owner,version,content,ticket} = b;
    edit((ticket?"本地模拟投递":"审核预览")+" · "+data.teachers[owner], `<pre>${esc(content)}</pre>`,
      ()=>api(ticket?"local-inbox":"approve","POST",{owner,version,content,ticket}));
  }
};
