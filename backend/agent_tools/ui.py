"""View navigation, spotlights, project switching and handoffs of persistent actions.

Client tools return the resolved command arguments for the browser command
bus (lib/agent-bridge.ts). ui.handoff never performs the action: the browser
spotlights the real button and reports when you pressed it.
"""
import re
from typing import Literal

from fastapi import HTTPException
from pydantic import Field

from .. import lifecycle
from .digest import ACTIVE_JOB, JOB_STATUS, ref, require_idle, short
from .registry import Args, ToolContext, ToolError, humanize, tool
from .results import resolve_work


PAGES = {'agent': 'J.A.R.V.I.S.', 'label': '資料標註', 'realtime': '影片與即時檢測', 'flow': '進階流程'}
EDITORS = {'models': '訓練／檢測模型', 'application': '應用流程'}
MODES = {'train': '訓練流程', 'inference': '檢測流程'}
NO_PROJECT = '目前沒有開啟專案，要先建立或開啟專案。'
NO_PROJECT_HINT = '先交棒 project.create，或用 project.open 開啟既有專案。'

# target: (page, anchor, label). Mirrors HANDOFF_TARGETS in lib/agent-bridge.ts.
HANDOFF_TARGETS = {
    'project.save': ('flow.models', 'project.save', '儲存草稿'),
    'project.create': ('any', 'project.create', '建立專案'),
    'flow.mode_train': ('flow.models', 'flow.mode.train', '切換到訓練流程'),
    'flow.mode_inference': ('flow.models', 'flow.mode.inference', '切換到檢測流程'),
    'training.start': ('flow.models', 'training.start', '開始訓練'),
    'calibration.run': ('flow.models', 'calibration.run', '執行校準'),
    'calibration.save': ('flow.models', 'calibration.save', '保存校準設定'),
    'calibration.adjust': ('flow.models', 'calibration.threshold', '調整判定門檻'),
    'version.publish': ('flow.models', 'publish.save', '發布檢測版本'),
    'version.activate': ('flow.models', 'flow.version-select', '選用檢測版本'),
    'images.upload': ('flow.models', 'images.upload', '上傳圖片'),
    'flow.region': ('flow.models', 'node-dialog.save', '框選檢查範圍'),
    'pipeline.configure': ('flow.application', 'pipeline.node-dialog.open', '設定節點參數'),
    'pipeline.save': ('flow.application', 'pipeline.save', '保存應用版本'),
    'realtime.start': ('realtime', 'realtime.start', '開始即時檢測'),
    'label.save': ('label', 'label.save', '保存標註'),
    'label.upload': ('label', 'label.upload-images', '上傳標註圖片'),
    'label.create_dataset': ('label', 'label.create-dataset', '建立標註資料集'),
    'custom_node.test': ('flow.application', 'custom.test', '測試自訂節點'),
    'custom_node.save': ('flow.application', 'custom.save', '保存自訂節點'),
}
HandoffTarget = Literal['project.save', 'project.create', 'flow.mode_train', 'flow.mode_inference', 'training.start',
                        'calibration.run', 'calibration.save', 'calibration.adjust', 'version.publish',
                        'version.activate', 'images.upload', 'flow.region', 'pipeline.configure', 'pipeline.save',
                        'realtime.start', 'label.save', 'label.upload', 'label.create_dataset', 'custom_node.test',
                        'custom_node.save']
WITHOUT_PROJECT = {'project.create', 'label.save', 'label.upload', 'label.create_dataset'}
HEAVY = {'training.start', 'calibration.run', 'realtime.start'}
# Mirrors the keys the browser preparers read (lib/page-agent.ts and the workbenches).
PREFILL_KEYS = {'project.create': {'name'}, 'version.publish': {'name'}, 'pipeline.save': {'name'},
                'label.create_dataset': {'name', 'mode'}, 'images.upload': {'split'},
                'flow.region': {'region'}, 'pipeline.configure': {'node'},
                'realtime.start': {'pipeline', 'video'}}

# Spotlight targets rendered as [data-agent-anchor] by the workbenches.
ANCHORS = frozenset({
    'project.save', 'project.create', 'project.create.submit', 'project.select', 'flow.mode.train',
    'flow.mode.inference', 'flow.mode.application', 'flow.version-select', 'flow.undo', 'flow.fit',
    'flow.validate', 'flow.inspector', 'node-dialog.open', 'images.upload', 'results.dialog', 'results.filter',
    'results.history-job', 'nav.agent', 'nav.label', 'nav.realtime', 'nav.flow', 'job.progress',
    'training.start', 'training.import-model', 'calibration.run', 'calibration.save', 'calibration.threshold',
    'calibration.confidence', 'publish.version-name', 'publish.save', 'publish.goto-inference',
    'label.dataset-select', 'label.create-dataset', 'label.upload-images', 'label.upload-folder',
    'label.upload-zip', 'label.add-class', 'label.save', 'label.save-next', 'label.mark-empty', 'label.prev',
    'label.next', 'label.canvas', 'label.class-option', 'label.binary-normal', 'label.binary-anomaly',
    'label.export', 'realtime.pipeline', 'realtime.source', 'realtime.upload-video', 'realtime.link-video',
    'realtime.video', 'realtime.start', 'realtime.stop', 'pipeline.save', 'pipeline.load', 'pipeline.select',
    'pipeline.new', 'pipeline.undo-agent', 'pipeline.preview', 'pipeline.create-custom', 'pipeline.model-select',
    'pipeline.node-dialog.open', 'pipeline.validate-issues', 'custom.generate', 'custom.test', 'custom.save',
    'custom.close',
})
ANCHOR_PREFIXES = ('palette:', 'pipeline.palette.', 'training.field.', 'node:', 'pnode:', 'label.box:')
ANCHOR = re.compile(r'^[a-z][A-Za-z0-9_.:@#-]{0,79}$')


def check_anchor(anchor: str) -> str:
    # Workbenches expose more anchors than the documented set; the browser
    # reports `visible: false` when an anchor is not on screen.
    anchor = anchor.strip()
    if ANCHOR.match(anchor):
        return anchor
    raise ToolError(f'畫面上沒有「{short(anchor, 30)}」這個位置。',
                    hint='可用例如 project.save、flow.validate、palette:<kind>、training.start、training.field.<設定>、'
                         'calibration.threshold、pipeline.save、realtime.start、label.save；'
                         '模型流程節點請改用 flow.select_node。')


def _page_text(page: str, editor: str | None) -> str:
    text = PAGES.get(page, page)
    return f'{text}・{EDITORS[editor]}' if editor else text


class NavigateArgs(Args):
    page: Literal['agent', 'label', 'realtime', 'flow']
    editor: Literal['models', 'application'] | None = None
    mode: Literal['train', 'inference'] | None = None


def _describe_navigate(args: NavigateArgs) -> str:
    if args.mode:
        return f'前往「{PAGES["flow"]}・{MODES[args.mode]}」'
    return f'前往「{_page_text(args.page, args.editor if args.page == "flow" else None)}」'


@tool('ui.navigate', title='切換頁面', domain='ui', risk='R1', executor='client', args=NavigateArgs,
      needs_project=False, page='any',
      description='切換分頁讓你看見操作位置；mode 切換訓練／檢測流程（有未保存草稿時會被拒絕，改交棒 flow.mode_*；'
                  '未保存的校準規則或版本名稱也會擋下切換）；其他 client 工具會自動換頁。',
      describe=_describe_navigate,
      anchor=lambda args: f'flow.mode.{args.mode}' if args.mode else f'nav.{args.page}')
def navigate(ctx: ToolContext, args: NavigateArgs):
    editor = (args.editor or 'models') if args.page == 'flow' else None
    if args.mode:
        # The browser switches only a saved draft; a dirty one needs the flow.mode_* handoff.
        if editor != 'models':
            raise ToolError('mode 只能用在進階流程的模型流程（page=flow）。')
        if not ctx.project_id:
            raise ToolError(NO_PROJECT, hint=NO_PROJECT_HINT)
    return {'page': args.page, 'editor': editor, 'mode': args.mode}


class NoArgs(Args):
    pass


@tool('ui.read_view', title='讀取畫面', domain='ui', risk='R0', executor='client', args=NoArgs,
      needs_project=False, page='any',
      description='讀取目前畫面：頁面、模式、未保存草稿、選取節點與各工作台狀態。',
      describe=lambda args: '讀取目前畫面與未保存草稿')
def read_view(ctx: ToolContext, args: NoArgs):
    return {}


class FocusArgs(Args):
    anchor: str = Field(description='如 training.start、palette:clahe')
    message: str = Field(min_length=1, max_length=60)


@tool('ui.focus', title='指出位置', domain='ui', risk='R0', executor='client', args=FocusArgs,
      needs_project=False, page='any',
      description='把焦點框移到畫面元素並顯示說明（不會按下）。',
      describe=lambda args: f'指出：{short(args.message, 40)}',
      anchor=lambda args: args.anchor.strip())
def focus(ctx: ToolContext, args: FocusArgs):
    return {'anchor': check_anchor(args.anchor), 'message': humanize(args.message.strip(), ctx) or args.message.strip()}


class ResultsArgs(Args):
    job: str
    filter: Literal['all', 'ng', 'ok', 'error'] = 'all'
    image: str | None = None
    view: Literal['overlay', 'heat', 'crop', 'original'] | None = None


@tool('ui.open_results', title='開啟結果', domain='ui', risk='R1', executor='client', args=ResultsArgs,
      page='flow.models',
      description='開啟結果視窗並篩選或選取圖片；ng／ok 篩選僅 PatchCore。',
      describe=lambda args: f'開啟 {args.job} 的結果' + (f'並選取 {args.image}' if args.image else ''))
def open_results(ctx: ToolContext, args: ResultsArgs):
    work_kind, job_id = resolve_work(ctx, args.job)
    if work_kind != 'job':
        raise ToolError('影片工作沒有結果視窗。', hint='影片工作請用 ui.watch_session 觀看。')
    job = ctx.api.get_job(job_id)
    method = job.get('method')
    if args.filter in ('ng', 'ok') and method != 'patchcore':
        raise ToolError('分類與偵測工作的結果只能篩選全部或執行失敗的圖片。', hint='filter 只能用 all 或 error。')
    if args.view == 'heat' and method != 'patchcore':
        raise ToolError('只有 PatchCore 工作有熱圖。', hint='請改用 view=overlay、crop 或 original。')
    rows = job.get('results') or []
    matches = {'all': lambda row: True, 'error': lambda row: bool(row.get('error')),
               'ng': lambda row: row.get('decision') == 'NG',
               'ok': lambda row: row.get('decision') == 'OK'}[args.filter]
    if rows and not any(matches(row) for row in rows):
        if args.filter == 'error':
            raise ToolError(f'{args.job} 沒有執行失敗的圖片。', hint='請改用 filter=all。')
        unscored = all(row.get('decision') == 'UNSCORED' for row in rows if not row.get('error'))
        raise ToolError(f'{args.job} 沒有判定為 {args.filter.upper()} 的結果'
                        + ('（這批結果尚未套用校準門檻，都是未判定）' if unscored else '') + '。',
                        hint='請改用 filter=all。')
    image_id = None
    if args.image:
        image_id = ctx.resolve('image', args.image)
        row = next((item for item in rows if item.get('image_id') == image_id), None)
        if row is None:
            raise ToolError(f'{args.job} 沒有 {args.image} 的結果。')
        if not matches(row):
            raise ToolError(f'{args.image} 不在這個篩選結果中。', hint='請改用 filter=all 或其他圖片。')
    return {'job_id': job_id, 'filter': args.filter, 'image_id': image_id, 'view': args.view}


class WatchArgs(Args):
    session: str


@tool('ui.watch_session', title='觀看影片工作', domain='ui', risk='R1', executor='client', args=WatchArgs,
      page='realtime', description='在即時檢測頁顯示影片工作的最新畫面、節點指標與近期事件（沒有逐格播放）。',
      describe=lambda args: f'在即時檢測頁觀看 {args.session}', anchor=lambda args: 'nav.realtime')
def watch_session(ctx: ToolContext, args: WatchArgs):
    return {'session_id': ctx.resolve('session', args.session)}


class Prefill(Args):
    name: str | None = Field(default=None, max_length=100)
    split: Literal['train', 'test', 'calibration'] | None = None
    mode: Literal['detection', 'classification', 'binary'] | None = Field(default=None,
                                                                          description='label.create_dataset')
    pipeline: str | None = None
    video: str | None = None
    region: Literal['roi', 'template_roi'] | None = Field(default=None, description='flow.region：roi＝ROI 裁切，template_roi＝定位模板')
    node: str | None = Field(default=None, max_length=128, description='pipeline.configure：應用節點 id')


class HandoffArgs(Args):
    target: HandoffTarget
    message: str = Field(min_length=1, max_length=80, description='提示框已框出按鈕並顯示操作名稱；只寫為何要按、按下後會怎樣')
    prefill: Prefill | None = None


def _count(ctx: ToolContext, query: str) -> int:
    with ctx.api.db() as connection:
        return connection.execute(query, (ctx.project_id,)).fetchone()[0]


def _jobs(ctx: ToolContext) -> list:
    """This project's jobs, newest first, with the few fields the training panel decides by."""
    with ctx.api.db() as connection:
        return connection.execute(
            "SELECT id, json_extract(body,'$.kind') AS kind, json_extract(body,'$.method') AS method, "
            "json_extract(body,'$.status') AS status, json_extract(body,'$.artifact_id') AS artifact_id, "
            "json_extract(body,'$.calibration.job_id') AS saved FROM jobs WHERE project_id=? "
            "ORDER BY json_extract(body,'$.created') DESC", (ctx.project_id,)).fetchall()


def _panel_artifact(ctx: ToolContext, project, jobs: list) -> dict | None:
    """The model the training panel works on (latestTrainingArtifactId in lib/training-flow.ts)."""
    identifier = next((row['artifact_id'] for row in jobs if row['method'] == project.method
                       and row['kind'] in ('training', 'calibration') and row['artifact_id']),
                      (project.calibration or {}).get('artifact_id'))
    if identifier:
        try:
            artifact = lifecycle.record('artifacts', ctx.project_id, identifier)
        except HTTPException:
            return None
        # The panel lists only live models of the current method.
        return None if artifact.get('deleted_at') or artifact.get('method') != project.method else artifact
    # Imported models have no job yet: the panel falls back to a ready model of the method.
    return next((item for item in lifecycle.records('artifacts', ctx.project_id)
                 if item.get('method') == project.method and item.get('status') == 'ready'
                 and not item.get('deleted_at')), None)


def _calibration_ready(ctx: ToolContext, project, jobs: list, artifact: dict, target: str):
    """calibration.save and calibration.adjust need the model's latest calibration completed without
    failed images; version.publish needs that calibration saved (the panel judges by the latest one)."""
    publish = target == 'version.publish'
    # The handoff that saves the calibration rules; calibration.adjust saves them too.
    save = 'calibration.save' if publish else target
    latest = next((row for row in jobs if row['kind'] == 'calibration' and row['method'] == project.method
                   and row['artifact_id'] == artifact['id']), None)
    then = '，之後才交棒 version.publish。' if publish else '。'
    if latest is None:
        raise ToolError('這個模型還沒有校準結果' + ('，發布前要先執行並保存校準。' if publish else '，要先執行校準。'),
                        hint=f'先交棒 calibration.run，用 jobs.wait 等它完成，再交棒 {save}' + then)
    alias = ref(ctx, 'job', latest['id']) or '最近一次校準'
    if latest['status'] in ACTIVE_JOB:
        raise ToolError(f'{alias} 還在執行，完成後才能' + ('保存並發布。' if publish else '保存。'),
                        hint=f'先用 jobs.wait 等 {alias} 完成' + ('，再交棒 calibration.save' if publish else '') + then)
    if latest['status'] != 'completed':
        raise ToolError(f'最近一次校準 {alias} {JOB_STATUS.get(latest["status"], latest["status"])}，要重新執行校準。',
                        hint=f'重新交棒 calibration.run，用 jobs.wait 等它完成，再交棒 {save}' + then)
    if publish:
        if latest['saved'] != latest['id']:
            setting = '判定門檻' if project.method == 'patchcore' else '最低信心'
            raise ToolError(f'最近一次校準的規則還沒保存，發布前要先由你確認{setting}並保存校準。',
                            hint=f'先 calibration.evaluate 試算，再交棒 calibration.adjust 請對方設定{setting}並保存 {alias} 的規則'
                                 + then)
        return
    failed = sum(bool(row.get('error')) for row in ctx.api.get_job(latest['id']).get('results') or [])
    if failed:
        raise ToolError(f'最近一次校準有 {failed} 張圖片執行失敗，不能保存。',
                        hint='換掉失敗的校準圖片（flow.set_images 或 images.upload，split=calibration）後，'
                             '重新交棒 calibration.run。')


def _preconditions(ctx: ToolContext, target: str):
    """Refuse handoffs whose button cannot succeed yet, saying what comes first.

    Only persisted facts are checked here; readiness that depends on the
    unsaved draft (training images, imported datasets) is checked by the
    browser preparers.
    """
    if target in HEAVY:
        require_idle(ctx)
    if target in ('version.publish', 'calibration.run', 'calibration.save', 'calibration.adjust'):
        project = ctx.api.load_project(ctx.project_id)
        jobs = _jobs(ctx)
        artifact = _panel_artifact(ctx, project, jobs)
        if artifact is None or artifact.get('status') != 'ready':
            raise ToolError('還沒有訓練完成的模型，要先完成訓練。',
                            hint='先交棒 training.start，並用 jobs.wait 等訓練完成。')
        # Classifier and detector models publish without a quality calibration unless imported; once
        # one has run, its minimum confidence is yours to confirm before the version is published.
        calibrated = any(row['kind'] == 'calibration' and row['method'] == project.method
                         and row['artifact_id'] == artifact['id'] for row in jobs)
        if target in ('calibration.save', 'calibration.adjust') or (target == 'version.publish' and (
                project.method == 'patchcore' or artifact.get('imported') or calibrated)):
            _calibration_ready(ctx, project, jobs, artifact, target)
    if target == 'version.activate' and not _count(
            ctx, "SELECT COUNT(*) FROM versions WHERE project_id=? AND json_extract(body,'$.deleted_at') IS NULL"):
        raise ToolError('還沒有檢測版本可以選用，要先完成校準並發布版本。', hint='先完成校準，再交棒 version.publish。')
    if target == 'realtime.start' and not _count(ctx, 'SELECT COUNT(*) FROM pipelines WHERE project_id=?'):
        raise ToolError('還沒有保存的應用流程，要先完成並保存應用流程。', hint='先完成應用流程並交棒 pipeline.save。')


@tool('ui.handoff', title='交給你操作', domain='ui', risk='R1', executor='pause', args=HandoffArgs,
      needs_project=False,
      description='永久操作一律交棒：標示真正的按鈕，等你按下後回報結果。',
      describe=lambda args: f'交給你：{HANDOFF_TARGETS[args.target][2]}',
      anchor=lambda args: HANDOFF_TARGETS[args.target][1])
def handoff(ctx: ToolContext, args: HandoffArgs):
    page, anchor, _ = HANDOFF_TARGETS[args.target]
    if args.target not in WITHOUT_PROJECT and not ctx.project_id:
        raise ToolError(NO_PROJECT, hint=NO_PROJECT_HINT)
    _preconditions(ctx, args.target)
    if args.target == 'calibration.adjust' and ctx.api.load_project(ctx.project_id).method != 'patchcore':
        # Classifiers and detectors decide by the minimum confidence, as the training panel shows.
        anchor = 'calibration.confidence'
    allowed = PREFILL_KEYS.get(args.target, set())
    prefill = {}
    if args.prefill:
        if args.prefill.name and args.prefill.name.strip() and 'name' in allowed:
            prefill['name'] = args.prefill.name.strip()
        if args.prefill.split and 'split' in allowed:
            prefill['split'] = args.prefill.split
        if args.prefill.mode and 'mode' in allowed:
            prefill['mode'] = args.prefill.mode
        if args.prefill.pipeline and 'pipeline' in allowed:
            prefill['pipeline'] = ctx.resolve('pipeline', args.prefill.pipeline)
        if args.prefill.video and 'video' in allowed:
            prefill['video'] = ctx.resolve('video', args.prefill.video)
        if args.prefill.region and 'region' in allowed:
            prefill['region'] = args.prefill.region
        if args.prefill.node and args.prefill.node.strip() and 'node' in allowed:
            prefill['node'] = args.prefill.node.strip()
    if args.target == 'pipeline.configure' and 'node' not in prefill:
        raise ToolError('沒有指定要請對方設定哪個應用節點。', hint='在 prefill.node 填節點 id（同 pipeline.set_params 的 node）。')
    message = args.message.strip()
    return {'kind': 'handoff', 'target': args.target, 'message': humanize(message, ctx) or message, 'prefill': prefill,
            'page': page, 'anchor': anchor}


class ProjectArgs(Args):
    project: str


@tool('project.open', title='開啟專案', domain='ui', risk='R1', executor='client', args=ProjectArgs,
      needs_project=False, page='any',
      description='切換到另一個既有專案（有未保存草稿時會被拒絕）。',
      describe=lambda args: f'開啟專案 {args.project}', anchor=lambda args: 'project.select')
def open_project(ctx: ToolContext, args: ProjectArgs):
    project_id = ctx.resolve('project', args.project)
    ctx.api.load_project(project_id)
    return {'project_id': project_id}

