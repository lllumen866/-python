import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import plotly.express as px

# ==============================================================================
# НАСТРОЙКА ШРИФТА ДЛЯ ПОДДЕРЖКИ КИРИЛЛИЦЫ (Задача 3.4)
# ==============================================================================
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# ==============================================================================
# ЗАДАЧА 1. ПОДГОТОВКА ДАННЫХ
# ==============================================================================
np.random.seed(42)

dates = pd.date_range(start='2025-01-01', end='2025-03-31', freq='D')  # 90 дней
channels = ['organic', 'ads', 'email', 'social']
regions = ['North', 'South', 'East', 'West']

rows = []
for i, d in enumerate(dates):
    trend = 1 + 0.005 * i
    weekday_factor = 1.15 if d.dayofweek < 5 else 0.85
    for ch in channels:
        ch_mult = {'organic': 1.2, 'ads': 1.5, 'email': 0.9, 'social': 1.0}[ch]
        for reg in regions:
            reg_mult = {'North': 1.1, 'South': 0.95, 'East': 1.05, 'West': 0.9}[reg]
            users = int(np.random.normal(loc=250 * ch_mult * reg_mult * weekday_factor, scale=35))
            users = max(users, 20)
            base_conv = {'organic': 0.045, 'ads': 0.032, 'email': 0.068, 'social': 0.028}[ch]
            conversion = np.clip(np.random.normal(loc=base_conv, scale=0.008), 0.005, 0.15)
            avg_check = np.random.normal(loc=1500, scale=200) * trend
            revenue = round(users * conversion * avg_check, 2)
            rows.append({
                'date': d,
                'revenue': revenue,
                'users': users,
                'conversion': round(conversion * 100, 2),
                'channel': ch,
                'region': reg
            })

df = pd.DataFrame(rows)
df.to_csv('dataset_lab6.csv', index=False)

daily = df.groupby('date', as_index=False).agg(
    revenue=('revenue', 'sum'),
    users=('users', 'sum'),
    conversion=('conversion', 'mean')
)

# ==============================================================================
# ЗАДАЧА 2. ОСНОВЫ MATPLOTLIB: figure, axes, plot
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Задача 2: Базовые графики Matplotlib (subplots)', fontsize=14, fontweight='bold')

# 2.1 Линейный график revenue по времени
axes[0].plot(daily['date'], daily['revenue'] / 1000, color='#1f77b4', linewidth=2)
axes[0].set_title('Динамика выручки по дням', fontsize=12)
axes[0].set_xlabel('Дата')
axes[0].set_ylabel('Выручка, тыс. руб.')
axes[0].xaxis.set_major_locator(mdates.DayLocator(interval=20))
axes[0].xaxis.set_major_formatter(mdates.DateFormatter('%d.%m'))
axes[0].tick_params(axis='x', rotation=30)
axes[0].grid(True, linestyle='--', alpha=0.5)

# 2.2 Гистограмма conversion
axes[1].hist(df['conversion'], bins=25, color='#2ca02c', edgecolor='white', alpha=0.8)
axes[1].set_title('Распределение конверсии', fontsize=12)
axes[1].set_xlabel('Конверсия, %')
axes[1].set_ylabel('Количество наблюдений')
axes[1].grid(True, linestyle='--', alpha=0.5)

# 2.3 Scatter users vs revenue
axes[2].scatter(df['users'], df['revenue'] / 1000, alpha=0.4, color='#ff7f0e', s=18)
axes[2].set_title('Зависимость выручки от числа пользователей', fontsize=12)
axes[2].set_xlabel('Пользователи, чел.')
axes[2].set_ylabel('Выручка, тыс. руб.')
axes[2].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig('task2_subplots.png', dpi=150)
plt.close(fig)

# ==============================================================================
# ЗАДАЧА 3. ПРОДВИНУТЫЕ ВОЗМОЖНОСТИ MATPLOTLIB
# ==============================================================================
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

fig, ax1 = plt.subplots(figsize=(12, 6))

color_rev = '#1f4e78'
line1, = ax1.plot(daily['date'], daily['revenue'] / 1000, color=color_rev, linewidth=2.2, label='Выручка (тыс. руб.)')
ax1.set_xlabel('Дата', fontsize=11)
ax1.set_ylabel('Выручка, тыс. руб.', color=color_rev, fontsize=11, fontweight='bold')
ax1.tick_params(axis='y', labelcolor=color_rev)
ax1.xaxis.set_major_locator(mdates.DayLocator(interval=10))
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%d.%m.%Y'))
plt.xticks(rotation=30)

ax2 = ax1.twinx()
color_usr = '#d95f02'
line2, = ax2.plot(daily['date'], daily['users'], color=color_usr, linewidth=2.0, linestyle='--', label='Пользователи (чел.)')
ax2.set_ylabel('Пользователи, чел.', color=color_usr, fontsize=11, fontweight='bold')
ax2.tick_params(axis='y', labelcolor=color_usr)
ax2.grid(False)

max_idx = daily['revenue'].idxmax()
max_date = daily.loc[max_idx, 'date']
max_rev_k = daily.loc[max_idx, 'revenue'] / 1000

ax1.annotate(
    f"Максимум: {max_rev_k:.1f} тыс. руб.\n({max_date.strftime('%d.%m.%Y')})",
    xy=(max_date, max_rev_k),
    xytext=(max_date - pd.Timedelta(days=25), max_rev_k * 0.92),
    arrowprops=dict(arrowstyle='->', color='crimson', lw=1.8),
    fontsize=10,
    fontweight='bold',
    color='crimson',
    bbox=dict(boxstyle='round,pad=0.3', facecolor='#fff5f5', edgecolor='crimson', alpha=0.9)
)

lines = [line1, line2]
ax1.legend(lines, [l.get_label() for l in lines], loc='upper left', frameon=True, fontsize=10)
ax1.set_title('Динамика выручки и числа пользователей (двойная ось Y)', fontsize=13, fontweight='bold', pad=12)

plt.tight_layout()
plt.savefig('task3_dual_axis.png', dpi=150)
plt.savefig('task3_dual_axis.svg', dpi=150)
plt.close(fig)

# ==============================================================================
# ЗАДАЧА 4. SEABORN: СТАТИСТИЧЕСКАЯ ВИЗУАЛИЗАЦИЯ
# ==============================================================================
sns.set_theme(style='whitegrid', palette='Set2')
plt.rcParams['font.family'] = 'DejaVu Sans'

# 4.1 Распределение conversion по каналам (histplot с KDE)
fig, ax = plt.subplots(figsize=(10, 5.5))
sns.histplot(data=df, x='conversion', hue='channel', kde=True, stat='density', common_norm=False, alpha=0.45, ax=ax)
ax.set_title('Задача 4.1: Распределение конверсии по каналам привлечения (hist + KDE)', fontsize=12, fontweight='bold')
ax.set_xlabel('Конверсия, %')
ax.set_ylabel('Плотность вероятности')
plt.tight_layout()
plt.savefig('task4_1_histplot_kde.png', dpi=150)
plt.close(fig)

# 4.2 Boxplot revenue по region и channel
fig, ax = plt.subplots(figsize=(11, 5.5))
sns.boxplot(data=df, x='region', y='revenue', hue='channel', ax=ax)
ax.set_title('Задача 4.2: Распределение выручки по регионам и каналам (Boxplot)', fontsize=12, fontweight='bold')
ax.set_xlabel('Регион')
ax.set_ylabel('Выручка, руб.')
ax.legend(title='Канал', loc='upper right')
plt.tight_layout()
plt.savefig('task4_2_boxplot.png', dpi=150)
plt.close(fig)

# 4.3 Violinplot conversion по region
fig, ax = plt.subplots(figsize=(9, 5.5))
sns.violinplot(data=df, x='region', y='conversion', hue='region', legend=False, inner='quartile', ax=ax)
ax.set_title('Задача 4.3: Распределение конверсии по регионам (Violinplot)', fontsize=12, fontweight='bold')
ax.set_xlabel('Регион')
ax.set_ylabel('Конверсия, %')
plt.tight_layout()
plt.savefig('task4_3_violinplot.png', dpi=150)
plt.close(fig)

# ==============================================================================
# ЗАДАЧА 6. PLOTLY: ИНТЕРАКТИВНЫЕ ГРАФИКИ
# ==============================================================================
# 6.1 Интерактивный line plot с несколькими каналами и hover-информацией
daily_ch = df.groupby(['date', 'channel'], as_index=False).agg(
    revenue=('revenue', 'sum'),
    users=('users', 'sum'),
    conversion=('conversion', 'mean')
)
fig_line = px.line(
    daily_ch, x='date', y='revenue', color='channel',
    title='Интерактивная динамика выручки по каналам привлечения',
    labels={'date': 'Дата', 'revenue': 'Выручка, руб.', 'channel': 'Канал', 'users': 'Пользователи', 'conversion': 'Конверсия, %'},
    hover_data={'users': True, 'conversion': ':.2f'}
)
fig_line.update_layout(hovermode='x unified', template='plotly_white')
# 6.4 Сохранение одного графика в standalone HTML
fig_line.write_html('plotly_interactive_line.html', include_plotlyjs='cdn')

# 6.2 Scatter с размером точек по users, цветом по region, и hover-данными
fig_scatter = px.scatter(
    df, x='conversion', y='revenue', size='users', color='region',
    hover_name='channel', hover_data=['date', 'users', 'conversion', 'revenue'],
    title='Зависимость выручки от конверсии (размер = пользователи, цвет = регион)',
    labels={'conversion': 'Конверсия, %', 'revenue': 'Выручка, руб.', 'region': 'Регион', 'users': 'Пользователи'},
    template='plotly_white'
)

# 6.3 Анимированный scatter, где кадры — недели
df['week'] = df['date'].dt.to_period('W').apply(lambda r: str(r.start_time.date()))
weekly_agg = df.groupby(['week', 'channel', 'region'], as_index=False).agg(
    revenue=('revenue', 'sum'),
    users=('users', 'sum'),
    conversion=('conversion', 'mean')
)
fig_anim = px.scatter(
    weekly_agg, x='users', y='revenue', size='conversion', color='region', symbol='channel',
    animation_frame='week', hover_name='channel',
    range_x=[weekly_agg['users'].min() * 0.85, weekly_agg['users'].max() * 1.1],
    range_y=[weekly_agg['revenue'].min() * 0.85, weekly_agg['revenue'].max() * 1.1],
    title='Анимированный scatter: динамика выручки и пользователей по неделям',
    labels={'users': 'Пользователи за неделю', 'revenue': 'Выручка за неделю, руб.', 'region': 'Регион', 'channel': 'Канал', 'week': 'Неделя'},
    template='plotly_white'
)