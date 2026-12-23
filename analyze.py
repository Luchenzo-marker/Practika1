import pandas as pd
import numpy as np

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 240)

# ---------- 1. Загрузка и подготовка ----------
df = pd.read_csv('students.csv', encoding='utf-8-sig')
df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
if 'Amount' in df.columns:
    df['Amount'] = pd.to_numeric(df['Amount'], errors='coerce')

df = df.sort_values(['ProcessInstanceId', 'EventIndex', 'Timestamp']).reset_index(drop=True)

for col in ['ActivityName', 'Role', 'Result', 'RequestType', 'EventType']:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip().replace({'nan': np.nan, 'None': np.nan})

print('ЗАГРУЗКА')
print(f'Событий: {len(df)}')
print(f'Процессов: {df["ProcessInstanceId"].nunique()}')
print('\nУникальные ActivityName:')
for a in sorted(df['ActivityName'].dropna().unique()):
    print('  -', repr(a))
print('\nEventType:')
print(df['EventType'].value_counts(dropna=False).to_string())
print('\nRole:')
print(df['Role'].value_counts(dropna=False).to_string())


# ---------- 2. Сводка процессов ----------
proc = df.groupby('ProcessInstanceId').agg(
    RequestType=('RequestType', 'first'),
    Amount=('Amount', 'first'),
    Result=('Result', 'last'),
    Start=('Timestamp', 'min'),
    End=('Timestamp', 'max'),
    Events=('EventId', 'count'),
).reset_index()
proc['Duration_h'] = (proc['End'] - proc['Start']).dt.total_seconds() / 3600

seq = (
    df.sort_values(['ProcessInstanceId', 'EventIndex'])
      .groupby('ProcessInstanceId')['ActivityName']
      .apply(lambda x: ' -> '.join(x.astype(str).tolist()))
      .reset_index(name='Sequence')
)
proc = proc.merge(seq, on='ProcessInstanceId', how='left')

print('\nСтатусы процессов:')
print(proc['Result'].value_counts(dropna=False).to_string())


# ---------- 3. Возвраты ----------
ret_mask = df['ActivityName'].eq('Согласование руководителем') & df['Result'].astype(str).str.lower().eq('return')
return_pids = set(df.loc[df['ActivityName'].eq('Доработка заявки'), 'ProcessInstanceId'])
return_pids |= set(df.loc[ret_mask, 'ProcessInstanceId'])
print(f'\nПроцессов с возвратом: {len(return_pids)}')


# ---------- 4. Справочники ----------
mandatory_standard = [
    'Регистрация заявки', 'Проверка заявки', 'Согласование руководителем',
    'Согласование бюджета', 'Исполнение заявки', 'Завершение',
]
mandatory_contract = [
    'Регистрация заявки', 'Проверка заявки', 'Согласование руководителем',
    'Согласование бюджета', 'Проверка договора', 'Исполнение заявки', 'Завершение',
]

# Ожидаемые роли. system допустим на автосоздании задач и авторегистрации.
allowed_roles = {
    'Регистрация заявки': {'requester', 'system'},
    'Проверка заявки': {'specialist'},
    'Согласование руководителем': {'manager'},
    'Согласование бюджета': {'finance'},
    'Проверка договора': {'legal'},
    'Исполнение заявки': {'procurement'},
    'Доработка заявки': {'requester', 'specialist', 'system'},
    'Внеплановая проверка': {'auditor'},
}

duration_limits_h = {
    'Проверка заявки': 24,
    'Согласование руководителем': 72,
    'Согласование бюджета': 72,
    'Проверка договора': 120,
    'Исполнение заявки': 168,
    'Доработка заявки': 72,
}


# ---------- 5. Поиск аномалий ----------
anomalies = []

def add_anomaly(pid, atype, explanation):
    anomalies.append((pid, atype, explanation))

def first_positions(acts, stages):
    pos = []
    for s in stages:
        try:
            idx = acts.index(s)
        except ValueError:
            idx = None
        if idx is not None:
            pos.append((s, idx))
    return pos

def check_order(pid, acts, stages, prefix, atype):
    pos = first_positions(acts, stages)
    for i in range(1, len(pos)):
        if pos[i][1] < pos[i - 1][1]:
            add_anomaly(
                pid, atype,
                f'{prefix}Нарушен порядок этапов: "{pos[i][0]}" выполнен раньше '
                f'"{pos[i-1][0]}". Риск: обход бизнес-процесса. '
                f'Проверить вручную: последовательность согласований и факт делегирования.'
            )
            break

groups = {pid: g.sort_values(['EventIndex', 'Timestamp']) for pid, g in df.groupby('ProcessInstanceId', sort=False)}

for _, row in proc.iterrows():
    pid = row['ProcessInstanceId']
    g = groups[pid]
    req = str(row['RequestType']) if pd.notna(row['RequestType']) else 'unknown'
    res = str(row['Result']).strip().lower() if pd.notna(row['Result']) else ''

    acts = g['ActivityName'].astype(str).tolist()
    acts_set = set(acts)
    was_return = pid in return_pids

    comp_mask = g['ActivityName'].eq('Завершение') | g['EventType'].eq('process_completed')
    comp = g[comp_mask]

    is_fulfilled = (res == 'fulfilled') or (
        not comp.empty and comp['Result'].astype(str).str.lower().eq('fulfilled').any()
    )
    is_rejected = (
        (res == 'rejected')
        or (not comp.empty and comp['Result'].astype(str).str.lower().eq('rejected').any())
        or g['Result'].astype(str).str.lower().eq('rejected').any()
    )
    is_closed = (not comp.empty) or (res in ('fulfilled', 'rejected')) or is_rejected

    # 5.1. Обязательные этапы для успешных (без двойного счёта по договору)
    if is_fulfilled:
        mand = mandatory_contract if req == 'contract' else mandatory_standard
        for m in mand:
            if m == 'Проверка договора':
                continue
            if m not in acts_set:
                add_anomaly(
                    pid, 'Отсутствует обязательный этап',
                    f'Успешная заявка типа {req} не содержит этап "{m}". '
                    f'Риск: исполнение без обязательного контроля. '
                    f'Проверить вручную: маршрут процесса и причину пропуска этапа.'
                )

    # 5.2. Contract без проверки договора (отдельно, без дубля с 5.1)
    if is_fulfilled and req == 'contract' and 'Проверка договора' not in acts_set:
        add_anomaly(
            pid, 'Нет проверки договора',
            'Договорная заявка завершена без этапа "Проверка договора" (роль legal). '
            'Риск: исполнение договора без юридической экспертизы. '
            'Проверить вручную: наличие согласования юриста вне системы.'
        )

    # 5.3. Возвраты и порядок этапов
    ret_events = g[
        g['ActivityName'].eq('Согласование руководителем')
        & g['Result'].astype(str).str.lower().eq('return')
    ]
    rework_events = g[g['ActivityName'].eq('Доработка заявки')]

    if is_fulfilled and was_return:
        if not ret_events.empty:
            last_ret_idx = ret_events['EventIndex'].max()
            if rework_events[rework_events['EventIndex'] > last_ret_idx].empty:
                add_anomaly(
                    pid, 'Возврат без доработки',
                    'Руководитель вернул заявку (Result=return), но после возврата нет активности '
                    '"Доработка заявки". Риск: возврат не обработан. '
                    'Проверить вручную: как исправлялись данные и почему процесс продолжился.'
                )

        if not rework_events.empty:
            last_rw_idx = rework_events['EventIndex'].max()
            seg = g[g['EventIndex'] > last_rw_idx]
            seg_acts = seg['ActivityName'].astype(str).tolist()

            req_after = ['Проверка заявки', 'Согласование руководителем', 'Согласование бюджета']
            if req == 'contract':
                req_after.append('Проверка договора')
            req_after.append('Исполнение заявки')

            for m in req_after:
                # если этап был в процессе, но пропал после последней доработки — это обход
                if m not in seg_acts and m in acts_set:
                    add_anomaly(
                        pid, 'Неполный маршрут после доработки',
                        f'После последней "Доработка заявки" не выполнен этап "{m}", '
                        f'хотя ранее он в процессе присутствовал. '
                        f'Риск: обход контроля после возврата. '
                        f'Проверить вручную: маршрут после исправлений.'
                    )

            check_order(
                pid, seg_acts, req_after,
                prefix='После последней "Доработка заявки": ',
                atype='Нарушен порядок этапов после доработки'
            )

    elif is_fulfilled and not was_return:
        mand = mandatory_contract if req == 'contract' else mandatory_standard
        check_order(
            pid, acts, mand,
            prefix='',
            atype='Нарушен порядок этапов'
        )

    # 5.4. Несоответствие роли
    # На task_created роль system не считаем нарушением (автосоздание задачи).
    seen_role_keys = set()
    for _, ev in g.iterrows():
        act = str(ev['ActivityName'])
        role = str(ev['Role']).strip() if pd.notna(ev['Role']) else ''
        if act not in allowed_roles or not role:
            continue
        if ev['EventType'] == 'task_created' and role == 'system':
            continue
        if role not in allowed_roles[act]:
            key = (pid, act, role)
            if key in seen_role_keys:
                continue
            seen_role_keys.add(key)
            expected = '/'.join(sorted(allowed_roles[act]))
            add_anomaly(
                pid, 'Несоответствие роли',
                f'Этап "{act}" выполнен/назначен ролью {role}, ожидается {expected}. '
                f'Риск: действие вне полномочий или не тем сотрудником. '
                f'Проверить вручную: права доступа и возможное делегирование.'
            )

        # 5.5. Внеплановая проверка без auditor (только по событиям с заполненной ролью)
    extra = g[
        g['ActivityName'].eq('Внеплановая проверка')
        & g['Role'].notna()
        & g['EventType'].eq('task_completed')
    ]
    if not extra.empty:
        bad = extra[~extra['Role'].astype(str).str.lower().isin(['auditor', 'system'])]
        if not bad.empty:
            add_anomaly(
                pid, 'Внеплановая проверка без auditor',
                f'Активность "Внеплановая проверка" завершена ролью {bad.iloc[0]["Role"]}, '
                f'а не auditor. Риск: проверка вне регламента. '
                f'Проверить вручную: основание проверки и полномочия исполнителя.'
            )

    # 5.6. Нарушен порядок времени
    ts = g[['EventIndex', 'Timestamp']].dropna(subset=['Timestamp']).sort_values('EventIndex')
    times = ts['Timestamp'].tolist()
    idxs = ts['EventIndex'].tolist()
    for i in range(1, len(times)):
        if times[i] < times[i - 1]:
            add_anomaly(
                pid, 'Нарушен порядок времени',
                f'Метка времени события {idxs[i]} раньше события {idxs[i-1]} по EventIndex. '
                f'Риск: искажение хронологии/ошибка выгрузки. '
                f'Проверить вручную: порядок событий в источнике.'
            )
            break

    # 5.7. Дубли завершения и события после завершения
    if len(comp) > 1:
        add_anomaly(
            pid, 'Дублирование завершения',
            f'В процессе {len(comp)} событий завершения. '
            f'Риск: двойное закрытие или сбой интеграции. '
            f'Проверить вручную: уникальность закрытия заявки.'
        )
    if not comp.empty:
        end_idx = comp['EventIndex'].min()
        after = g[(g['EventIndex'] > end_idx) & (~comp_mask)]
        if not after.empty:
            add_anomaly(
                pid, 'События после завершения',
                f'После "Завершение" зафиксировано ещё {len(after)} событий '
                f'(например, "{after.iloc[0]["ActivityName"]}"). '
                f'Риск: процесс продолжается после закрытия. '
                f'Проверить вручную: возможные дубли или ошибочное закрытие.'
            )

    # 5.8. Продолжение после отказа
    rej_mask = g['Result'].astype(str).str.lower().eq('rejected')
    if rej_mask.any():
        first_rej_idx = g.loc[rej_mask, 'EventIndex'].min()
        after_rej = g[(g['EventIndex'] > first_rej_idx) & (~comp_mask)]
        susp_acts = {
            'Проверка заявки', 'Согласование руководителем',
            'Согласование бюджета', 'Проверка договора', 'Исполнение заявки'
        }
        susp = after_rej[after_rej['ActivityName'].isin(susp_acts)]
        if not susp.empty:
            add_anomaly(
                pid, 'Продолжение после отказа',
                f'После Result=rejected зафиксированы этапы: '
                f'{", ".join(susp["ActivityName"].unique()[:3])}. '
                f'Риск: исполнение отклонённой заявки. '
                f'Проверить вручную: правомерность продолжения.'
            )
        if is_fulfilled and res != 'rejected':
            add_anomaly(
                pid, 'Продолжение после отказа',
                'В процессе есть Result=rejected, но заявка завершена как fulfilled. '
                'Риск: отказ проигнорирован. '
                'Проверить вручную: кто и на каком основании возобновил заявку.'
            )

    # 5.9. Незавершённые задачи в закрытом процессе
    if is_closed:
        terminal_events = {'task_completed', 'task_cancelled', 'task_skipped', 'task_closed'}
        for tid in g['TaskId'].dropna().unique():
            tg = g[g['TaskId'] == tid]
            has_created = tg['EventType'].eq('task_created').any()
            has_terminal = tg['EventType'].isin(terminal_events).any()
            if has_created and not has_terminal:
                act = tg['ActivityName'].dropna().iloc[0] if tg['ActivityName'].notna().any() else ''
                add_anomaly(
                    pid, 'Незавершённая задача в закрытом процессе',
                    f'В закрытом процессе задача TaskId={tid} ("{act}") имеет task_created, '
                    f'но нет task_completed/отмены. '
                    f'Риск: потерянное событие или ручное закрытие. '
                    f'Проверить вручную: статус задачи и полноту лога.'
                )


# ---------- 6. Длительности задач ----------
tasks = df[df['TaskId'].notna()]
rows = []
for tid, tg in tasks.groupby('TaskId'):
    created = tg.loc[tg['EventType'].eq('task_created'), 'Timestamp'].dropna()
    completed = tg.loc[tg['EventType'].eq('task_completed'), 'Timestamp'].dropna()
    if not created.empty and not completed.empty:
        dur = (completed.min() - created.min()).total_seconds() / 60
        rows.append({
            'ProcessInstanceId': tg['ProcessInstanceId'].iloc[0],
            'TaskId': tid,
            'ActivityName': tg['ActivityName'].iloc[0],
            'RequestType': tg['RequestType'].iloc[0],
            'Role': tg['Role'].dropna().iloc[0] if tg['Role'].notna().any() else None,
            'Duration_min': dur,
        })

task_dur = pd.DataFrame(rows)

if not task_dur.empty:
    for _, t in task_dur.iterrows():
        if t['Duration_min'] < 0:
            add_anomaly(
                t['ProcessInstanceId'], 'Отрицательная длительность задачи',
                f'Для TaskId={t["TaskId"]} ("{t["ActivityName"]}") время завершения раньше создания '
                f'({t["Duration_min"]:.1f} мин). Риск: ошибка меток времени. '
                f'Проверить вручную: корректность Timestamp.'
            )
        limit_h = duration_limits_h.get(t['ActivityName'])
        if limit_h and t['Duration_min'] > limit_h * 60:
            add_anomaly(
                t['ProcessInstanceId'], 'Аномальная длительность',
                f'Этап "{t["ActivityName"]}" ({t["RequestType"]}) длился '
                f'{t["Duration_min"]/60:.1f} ч при пороге {limit_h} ч. '
                f'Риск: задержка/зависание процесса (длительность календарная, включает ожидание и выходные). '
                f'Проверить вручную: причины задержки и внешние согласования.'
            )

    duration_stats = task_dur.groupby(['ActivityName', 'RequestType'])['Duration_min'].agg(
        count='count',
        median_h=lambda s: s.median() / 60,
        p90_h=lambda s: s.quantile(0.90) / 60,
        p95_h=lambda s: s.quantile(0.95) / 60,
    ).reset_index()
    duration_stats['threshold_h'] = duration_stats['ActivityName'].map(duration_limits_h)
    duration_stats.to_csv('duration_stats.csv', index=False, encoding='utf-8-sig')
else:
    duration_stats = pd.DataFrame()


# ---------- 7. Подозрительные суммы ----------
if 'Amount' in df.columns:
    amt = proc[['ProcessInstanceId', 'RequestType', 'Amount']].copy()
    amt['Amount'] = pd.to_numeric(amt['Amount'], errors='coerce')
    for req_type, grp in amt.groupby('RequestType', dropna=False):
        valid = grp['Amount'].dropna()
        if valid.empty:
            continue
        bad_low = grp[grp['Amount'] <= 0]
        for _, r in bad_low.iterrows():
            add_anomaly(
                r['ProcessInstanceId'], 'Некорректная сумма',
                f'Сумма заявки {r["Amount"]} для типа {req_type} ≤ 0. '
                f'Риск: ошибка реквизитов. Проверить вручную: заполнение суммы.'
            )
        if len(valid) >= 10:
            q1, q3 = valid.quantile(0.25), valid.quantile(0.75)
            iqr = q3 - q1
            upper_iqr = q3 + 5 * iqr if iqr > 0 else valid.quantile(0.99)
            upper = max(upper_iqr, valid.quantile(0.995))
            high = grp[grp['Amount'] > upper]
            for _, r in high.iterrows():
                add_anomaly(
                    r['ProcessInstanceId'], 'Подозрительная сумма',
                    f'Сумма заявки {r["Amount"]} для типа {req_type} выше порога {upper:.1f} '
                    f'(Q3+5·IQR / 99.5-й перцентиль). Риск: нетипичная сумма требует подтверждения. '
                    f'Проверить вручную: обоснование бюджета.'
                )


# ---------- 8. Сохранение и итоги ----------
anom_df = pd.DataFrame(
    anomalies, columns=['ProcessInstanceId', 'AnomalyType', 'Explanation']
).drop_duplicates().reset_index(drop=True)

anom_df.to_csv('anomalies.csv', index=False, encoding='utf-8-sig')
task_dur.to_csv('task_durations.csv', index=False, encoding='utf-8-sig')

print('\nИТОГИ')
print(f'Всего процессов: {len(proc)}')
print(f'  fulfilled: {(proc["Result"].astype(str).str.lower() == "fulfilled").sum()}')
print(f'  rejected:  {(proc["Result"].astype(str).str.lower() == "rejected").sum()}')
print(f'  открытых:  {(~proc["Result"].astype(str).str.lower().isin(["fulfilled", "rejected"])).sum()}')
print(f'\nНайдено строк аномалий: {len(anom_df)}')
print(f'Уникальных процессов с аномалиями: {anom_df["ProcessInstanceId"].nunique()}')
print('\nРаспределение по типам:')
print(anom_df['AnomalyType'].value_counts().to_string())

if not duration_stats.empty:
    print('\nСтатистика длительностей (для отчёта):')
    print(duration_stats.to_string(index=False))

print('\nПервые 25 строк anomalies.csv:')
print(anom_df.head(25).to_string(index=False))

print('\nУникальные процессы по типам:')
print(anom_df.groupby('AnomalyType')['ProcessInstanceId'].nunique().to_string())
