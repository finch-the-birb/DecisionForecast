# Глава 4. Конформная эллипсоидальная оптимизация портфеля (Стадия 2): математический аппарат и дифференцируемый слой

Переход от распределений доходности отдельных активов (Стадия 1) к портфелю на сбалансированной панели акций, ADR и REIT США ($N = 299$ после исключения фонда BSV) образует самостоятельную задачу оптимизации. Модели Стадии 1 точно оценивают условную дисперсию, стоимость под риском (VaR) и ожидаемые потери в хвосте (ES, или CVaR). Однако медиана $\hat q^{(0.50)}$ близка к нулю (точность знака 41–49%). Подстановка таких прогнозов или маргинальных интервалов в оптимизатор Марковица (Markowitz, 1952) вызывает смещение отбора и высокую оборачиваемость.

На вход Стадии 2 поступают некалиброванные квантили первого этапа $(\hat q^{(0.05)}, \hat q^{(0.50)}, \hat q^{(0.95)})$. Для расширенного левохвостового режима оценки масштаба ожидаемых потерь (далее T1) передаётся вся сетка $\tau \le 0.05$. Такая однократная схема исключает двойную калибровку. В главе описаны конформная эллипсоидальная оптимизация SOCP на симплексе с ограничением концентрации и фильтры оборачиваемости: статическое экспоненциальное сглаживание EWMA ($\lambda = 0.90$), событийный фильтр масштаба (далее T2) и левохвостовой масштаб T1. Сравнительная номенклатура схем калибровки (Cal-0–Cal-5) введена в разд. 4.3.3 (табл. 4.1). Семейство портфельных стратегий (Port-0–Port-5) описано в разд. 4.7 (табл. 4.2). Участки валидации для адаптации LoRA (Val-1) и прогрева калибратора (Val-2) определены в разд. 4.2.1. В разд. 4.4.4 приведены строгие доказательства теорем 1–2, следствия 1 и предложения 1(a), после чего описаны дифференцируемый слой Вудбери для LoRA и тесты множественного сравнения.

---

## 4.1. Декомпозиция четырёх структурных проблем конформной оптимизации

Построение робастного портфеля на панели $N = 299$ акций (горизонт прогноза $H = 10$ торговых дней, целевое доверие $1 - \alpha = 0.90$, $\alpha = 0.10$) требует разрешения четырёх структурных проблем.

**1. Смещение отбора маргинальных интервалов.**
Потикерная конформная регрессия (CQR; ниже в табл. 4.1 — схема Cal-1) гарантирует $\mathbb P(Y_{t,k} \ge L_{t,k}) \ge 1 - \alpha$ отдельно по каждому активу $k$. Однако оптимизатор решает $\max_{w \in \Delta_N} w^\top L_t$ сразу по всем $N$ бумагам и систематически отбирает активы с завышенными нижними границами $L_{t,k}$. Из-за накопления пробоев по 299 координатам совместное покрытие прямоугольной области Cal-1 падает до 0.0–0.1%. По предложению 3.3 работы Yeh et al. (2025), оценка $-w^\top Y_t \le \max_{y \in \mathcal C_t} (-w^\top y)$ верна равномерно по $w \in \Delta_N$ только при совместном покрытии $\mathbb P(Y_t \in \mathcal C_t) \ge 1 - \alpha$. Совместный эллипсоид $\mathcal E_t = \lbrace y \in \mathbb R^N : \Vert \hat\Omega_t^{-1/2} (y - \bar\mu_t) \Vert_2 \le r_t \rbrace$ (Chenreddy & Delage, 2024) даёт замкнутый максимум линейного убытка:

$$
\max_{y \in \mathcal E_t} (-w^\top y) = -w^\top \bar\mu_t + r_t \sqrt{w^\top \hat\Omega_t w},
$$

который не зависит от выбора вектора весов $w$.

**2. Проклятие размерности и переобучение Марченко–Пастура ($N = 299 > M = 250$).**
При $N > M$ выборочная ковариация имеет ранг не выше $M - 1$ и вырождена. Скоринг остатков $S_i$ по матрице, оценённой на тех же $M$ строках, занижает невязки и вызывает недопокрытие. Решением служит $K$-факторная ковариация $\hat\Sigma_{u,t} = B_t B_t^\top + \Psi_t$ с адаптивной регуляризацией (стягиванием). Она обращается формулой Вудбери за $O(N K^2 + K^3)$ при строго однократном вневыборочном скоринге (разд. 4.3).

**3. Эрозия доходности издержками и шум среднего.**
При $\hat q^{(0.50)} \approx 0$ шум среднего и высокочастотный шум оценок масштаба $\hat\sigma_{t,k}$ раздувают оборачиваемость. У негладких нейросетей она достигает 22.5–28.3% за ребалансировку против 16.1% у GARCH-X, и комиссии 5–10 б.п. на сторону съедают значительную часть валовой премии. Поэтому базовым принят режим чистой минимизации риска ($\bar\mu_t \equiv 0$, с отдельной проверкой $\bar\mu_t = c_\mu \hat q_t^{\mathrm{fun}}$). Он дополняется статическим сглаживанием EWMA ($\lambda_{\mathrm{EWMA}} = 0.90$), снижающим оборачиваемость на 43–56% (разд. 4.2.4).

**4. Коллапс градиента порядковых статистик (Yeh et al., 2025, теорема D.1).**
Прямое дифференцирование через квантиль $r(\theta) = S_{(k)}(\theta)$, где $k = \lceil (1 - \alpha)(M + 1) \rceil$, даёт кусочно-негладкую производную:

$$
\frac{\mathrm d r(\theta)}{\mathrm d \theta} = \begin{cases} \dfrac{\mathrm d S_{\sigma(k)}(\theta)}{\mathrm d \theta}, & \alpha \ge \dfrac{1}{M + 1}, \\ 0, & \text{иначе,} \end{cases}
$$

где $\sigma$ — сортирующая перестановка оценок. Весь градиент проходит через единственный граничный день $\sigma(k)$ и обнуляется на остальных $M - 1$ днях. В адаптере LoRA градиент через конформный радиус отключается ($\partial r_{t,\mathrm{fixed}} / \partial \Delta W \equiv 0$). Дифференцируемый слой Каруша–Куна–Таккера (ККТ) работает по формуле Вудбери за $O(m K^2 + K^3)$. Гарантия покрытия восстанавливается свежей причинной перекалибровкой (разд. 4.5).

---

## 4.2. Каузальный протокол, многошаговая агрегация прогнозов и управление оборачиваемостью

### 4.2.1. Четырёхэтапное разделение и созревшее окно

При горизонте $H = 10$ исход прогноза из дня $i$ раскрывается в день $i + H$. Каждый годовой период (2021–2023 гг.) делится на четыре изолированных участка. Это обучение Стадии 1 (Train), ранняя остановка с адаптацией LoRA (Val-1), прогрев калибратора с отбором гиперпараметров (Val-2) и вневыборочный тест (Test). Между соседними участками выдерживается защитный буфер $9 + 14 = 23$ торговых дня. Все фиксированные модели оцениваются в непрерывной 752-дневной склейке ежедневной переоценки по рынку с сохранением декабрьских дней. Исполнение идёт с задержкой $T+1$ по ценам закрытия, а из доходности вычитается дневная ставка 3-месячных казначейских векселей США $r_{f,t}$. Созревшее окно длины $M = 250$ в день $t$ задаётся множеством:

$$
\mathcal I_{\mathrm{cal}}^{(t, h)} = \lbrace i \in \mathbb Z : \max(i_{\min}, t - h - M + 1) \le i \le t - h \rbrace,
$$

где $i_{\min} = 0$ для фиксированных стратегий без адаптации (Port-0–Port-4; табл. 4.2) и $i_{\min} = t_{\mathrm{cal},0}$ (начало калибровочного прогрева после адаптации) для LoRA-стратегий. Такое правило строго соблюдает причинность $i + h \le t$.

### 4.2.2. Многошаговая агрегация прогнозов и шкалы доходности

Опора только на конечный шаг $h = H$ игнорирует промежуточные просадки, а только на $h = 1$ — расходится с шагом ребалансировки $h_{\mathrm{reb}} \in \lbrace 5, 10 \rbrace$. Взвешенная многошаговая агрегация прогнозов с затуханием $\beta = 0.85$ объединяет все шаги $h = 1, \dots, H$:

$$
\omega_h = \frac{\beta^{h-1}}{\sum_{j=1}^{H} \beta^{j-1}}, \qquad Y_{t,k}^{\mathrm{fun}} = \sum_{h=1}^{H} \omega_h Y_{t,k,h}, \qquad \hat q_{t,k}^{\mathrm{fun}} = \sum_{h=1}^{H} \omega_h \hat q_{t,k,h}^{(0.50)}.
$$

В стратегиях Port-0–Port-3 вес сосредоточен в одном шаге $h = \min(h_{\mathrm{reb}}, H)$. В модификациях с полной многошаговой агрегацией ($\beta = 0.85$) работают Port-3b (калибровка Cal-4 без масштабирования экспозиции), Port-3c (та же агрегация со схемой Cal-5), Port-4 и Port-5. Калибровка и задача SOCP оперируют линейной комбинацией логарифмических доходностей $w^\top Y_t^{\mathrm{fun}}$, а ежедневная переоценка по рынку переводит однодневные значения в точные простые доходности $R_{t+1,k} = \exp(Y_{t,k,1}) - 1$. Принудительный учёт делистинга и корпоративных выходов на последнем доступном баре реализован единообразно для задержек исполнения 0 и 1 торгового дня. При отсутствии прогноза средней доходности ($\bar\mu_t \equiv 0$) вектор дрейфа равен нулю; в абляционном эксперименте со сжатым средним полагается $\bar\mu_{t,k} = c_\mu \hat q_{t,k}^{\mathrm{fun}}$ при $c_\mu = 0.25$.

### 4.2.3. Извлечение масштаба риска: межквантильный размах и T1 (Downside-ES)

В режиме чистой минимизации риска ($\bar\mu_t \equiv 0$) прогноз Стадии 1 входит в матрицу ковариации $\hat\Omega_t$ через масштаб $\hat\sigma_t$. Базовый симметричный экстрактор использует некалиброванные квантили $\tau_{\mathrm{low}} = 0.05$ и $\tau_{\mathrm{high}} = 0.95$ ($\Phi^{-1}(0.95) - \Phi^{-1}(0.05) \approx 3.2897$, пол $\sigma_{\mathrm{floor}} = 10^{-4}$):

$$
\hat s_{t,k,h} = \max\left(\frac{\max(\hat q_{t,k,h}^{(0.95)} - \hat q_{t,k,h}^{(0.05)}, 0)}{\Phi^{-1}(0.95) - \Phi^{-1}(0.05)}, \sigma_{\mathrm{floor}}\right), \qquad \hat\sigma_{t,k} = \max\left(\sum_{h=1}^{H} \omega_h \hat s_{t,k,h}, \sigma_{\mathrm{floor}}\right).
$$

Такой масштаб игнорирует 12 из 15 узлов сетки и симметрично реагирует на скачки вверх. Расширение T1 (левохвостовой масштаб ES) задействует весь левый хвост $\tau \le \alpha_{\mathrm{ES}} = 0.05$ (узлы 0.005–0.05). Оно опирается на совместную согласованность пары VaR–ES (Dimitriadis & Bayer, 2019). По левой ветви вычисляется трапециевидный интеграл с постоянным продолжением на $[0, \tau_0]$:

$$
\mathrm{ES}_{t,k,h}^{\mathrm{left}} = \frac{1}{\alpha_{\mathrm{ES}}} \left( \tau_0 \hat q_{t,k,h}^{(\tau_0)} + \sum_{j=0}^{J-1} \frac{\hat q_{t,k,h}^{(\tau_j)} + \hat q_{t,k,h}^{(\tau_{j+1})}}{2} (\tau_{j+1} - \tau_j) \right),
$$

где $\tau_J = \alpha_{\mathrm{ES}}$. Далее строится медианно-центрированный левохвостовой масштаб:

$$
\hat s_{t,k,h}^{\mathrm{down}} = \max\left(\frac{\max(\hat q_{t,k,h}^{(0.50)} - \mathrm{ES}_{t,k,h}^{\mathrm{left}}, 0)}{c_{\mathcal N}(\alpha_{\mathrm{ES}})}, \sigma_{\mathrm{floor}}\right), \qquad c_{\mathcal N}(\alpha) = \frac{\phi(\Phi^{-1}(\alpha))}{\alpha},
$$

который полностью инвариантен к выбросам в правом хвосте ($\tau > 0.50$). Эмпирическая проверка режима T1 (Глава 5) служит прямой проверкой компромисса между асимметричностью хвоста и дисперсией оценки крайних квантилей на конечных выборках.

### 4.2.4. Управление оборачиваемостью: статическое сглаживание EWMA(0.90) и лог-симметричный фильтр T2

В динамическом распределении капитала при линейных транзакционных издержках оптимальное правило сочетает текущий сигнал риска с плавным отслеживанием прежней позиции (Gârleanu & Pedersen, 2013; Fleming, Kirby & Ostdiek, 2001, 2003). Вместо усложнения решателя мы сравниваем два причинных фильтра временной шкалы $\hat\sigma_{t,k}$.

**Статическое сглаживание EWMA ($\lambda = 0.90$)** имеет единственный параметр $\lambda_{\mathrm{EWMA}} = 0.90$ (полураспад около 6.6 торгового дня). Оно инициализируется в первый доступный день $t_0(k)$ и обновляется по правилу:

$$
\tilde\sigma_{t,k} = \begin{cases} \hat\sigma_{t,k}, & t = t_0(k), \\ \lambda_{\mathrm{EWMA}} \tilde\sigma_{t-1,k} + (1 - \lambda_{\mathrm{EWMA}}) \hat\sigma_{t,k}, & t > t_0(k), \quad (t, k) \text{ доступно}, \\ \tilde\sigma_{t-1,k}, & t > t_0(k), \quad \text{пропуск}, \end{cases}
$$

с ограничением снизу $\tilde\sigma_{t,k} \ge \sigma_{\mathrm{floor}}$.

**Фиксированный лог-симметричный событийный фильтр T2** проверяет необходимость сброса памяти при скачках волатильности или новостях. Асимметричный порог заменён на несмещённую лог-симметричную меру скачка:

$$
\Delta_{t,k}^{\log} = \left\lvert \ln \frac{\max(\hat\sigma_{t,k}, \sigma_{\mathrm{floor}})}{\max(\tilde\sigma_{t-1,k}, \sigma_{\mathrm{floor}})} \right\rvert,
$$

$$
z_{t,k}^{\mathrm{jump}} = \max(0, \Delta_{t,k}^{\log} - \delta_0) + b \mathbb I[m_{t,k} > 0] \mathbb I[\Delta_{t,k}^{\log} > \delta_0],
$$

$$
\lambda_{t,k} = \max\left(\lambda_{\min}, \lambda_{\max} \exp(-\kappa_J z_{t,k}^{\mathrm{jump}})\right), \qquad \tilde\sigma_{t,k} = \lambda_{t,k} \tilde\sigma_{t-1,k} + (1 - \lambda_{t,k}) \hat\sigma_{t,k},
$$

где $\lambda_{\max} = 0.90$, $\lambda_{\min} = 0.15$, $\kappa_J = 3.0$, порог $\delta_0 = 0.25$. Число заголовков по активу $k$ в день $t$ равно $m_{t,k}$. Коэффициент $b$ принимает значения $0.50$ (с новостным сбросом) и $0.0$ (только ценовые скачки). При $b = 0$ и $\kappa_J = 0$ фильтр точно вырождается в статическое сглаживание EWMA ($\lambda = 0.90$).

Без изменения оптимизатора на вход Стадии 2 также подаются некалиброванные квантили фильтра новизны T3 (Tetlock, 2011; Glasserman & Mamaysky, 2019) и блока переноса риска T4 (см. Главу 2).

---

## 4.3. Малоранговая $K$-факторная ковариация и конформная иерархия схем калибровки

### 4.3.1. Факторная ковариация с адаптивной регуляризацией нагрузок

Пусть $\mathcal A_t \subseteq \lbrace 1, \dots, N \rbrace$ — множество активных торгуемых активов в день $t$ ($N_{\mathrm{act}} = |\mathcal A_t|$). Эффективный объём выборки в созревшем окне $\mathcal I_{\mathrm{cal}}^{(t, h)}$ равен числу дат с хотя бы одним наблюдением по активным бумагам. Это число задаётся суммой:

$$
M_{\mathrm{eff}} = \sum_{i \in \mathcal I_{\mathrm{cal}}^{(t, h)}} \mathbb I\left[\exists k \in \mathcal A_t : (i, k) \text{ доступно}\right].
$$

По стандартизованным остаткам $u_{i,k} = (Y_{i,k}^{\mathrm{fun}} - \bar\mu_{i,k}) / \tilde\sigma_{i,k}$ строится центрированная матрица $X_t \in \mathbb R^{M_{\mathrm{eff}} \times N_{\mathrm{act}}}$, столбцы которой делятся на $\sqrt{n_k - 1}$, с выборочными дисперсиями $v_k$. При $M_{\mathrm{eff}} < M_{\mathrm{cov}}$ ($M_{\mathrm{cov}} = 30$) ковариация берётся диагональной ($B_t = 0$, $\Psi_{t,kk} = \max(v_k, \psi_{\mathrm{floor}})$). При $M_{\mathrm{eff}} \ge M_{\mathrm{cov}}$ вычисляется сингулярное разложение $X_t = U_t S_t V_t^\top$ ранга $K_{\mathrm{eff}} = \min(K, \mathrm{rank}(X_t))$ ($K = 10$). Адаптивная регуляризация (стягивание) задаётся в духе Ledoit & Wolf (2004):

$$
\delta_{\mathrm{eff}} = \max\left(\delta_{\mathrm{cov}}, \min\left(0.65, \frac{N_{\mathrm{act}}}{N_{\mathrm{act}} + 2 M_{\mathrm{eff}}}\right)\right), \qquad \delta_{\mathrm{cov}} = 0.05.
$$

Матрица факторных нагрузок $B_t \in \mathbb R^{N \times K}$ и диагональ $\Psi_t = \mathrm{diag}(\psi_t)$ с полом $\psi_{\mathrm{floor}} = 10^{-4}$ задаются формулами ниже. Для неактивных бумаг нагрузки обнулены, а остаточная дисперсия фиксирована ($B_{t,k} = 0$, $\psi_{t,k} = 1$).

$$
B_{t, \mathcal A_t} = \sqrt{1 - \delta_{\mathrm{eff}}} V_{t, 1:K_{\mathrm{eff}}} \mathrm{diag}(s_{t, 1:K_{\mathrm{eff}}}), \qquad \psi_{t,k} = \max\left(v_k - \sum_{j=1}^{K_{\mathrm{eff}}} B_{t,kj}^2, \psi_{\mathrm{floor}}\right).
$$

Полная ковариация сохраняет структуру «диагональ плюс ранг $K$»:

$$
\hat\Omega_t = D_{\sigma,t} (B_t B_t^\top + \Psi_t) D_{\sigma,t} = F_t F_t^\top + D_t, \qquad F_t = D_{\sigma,t} B_t, \qquad D_t = \mathrm{diag}(d_t) = D_{\sigma,t}^2 \Psi_t \succ 0,
$$

где $D_{\sigma,t} = \mathrm{diag}(\tilde\sigma_t)$ и $d_{t,k} = \tilde\sigma_{t,k}^2 \psi_{t,k}$.

### 4.3.2. Точное обращение и отбеливание Вудбери за $O(N K^2 + K^3)$

В отбеленных факторных координатах $A_t = D_t^{-1/2} F_t \in \mathbb R^{N \times K}$ вся корреляционная структура сосредоточена в $K$-мерном подпространстве. По разложению Холецкого матрицы ёмкости $C_t = I_K + A_t^\top A_t = L_C L_C^\top$ формула Вудбери даёт $\hat\Omega_t^{-1} v$ за $O(N K + K^2)$:

$$
\hat\Omega_t^{-1} v = D_t^{-1} v - D_t^{-1} F_t (L_C L_C^\top)^{-1} (F_t^\top D_t^{-1} v).
$$

Из спектрального разложения $A_t^\top A_t = W \Lambda W^\top$ ($\Lambda = \mathrm{diag}(\lambda_1, \dots, \lambda_K) \succeq 0$) и матрицы $G_t = A_t W \mathrm{diag}(\gamma) W^\top$ получается точный симметричный оператор отбеливания:

$$
\gamma_j = \begin{cases} \dfrac{1 - (1 + \lambda_j)^{-1/2}}{\lambda_j}, & \lambda_j > 10^{-12}, \\ \dfrac{1}{2} - \dfrac{3}{8} \lambda_j, & \lambda_j \le 10^{-12}, \end{cases} \qquad M_{\mathrm{white}} = (I_N - G_t A_t^\top) D_t^{-1/2}.
$$

Поскольку $(I_N - G_t A_t^\top)^2 = (I_N + A_t A_t^\top)^{-1}$, выполняется $M_{\mathrm{white}}^\top M_{\mathrm{white}} = \hat\Omega_t^{-1}$. Норма Махаланобиса $\Vert M_{\mathrm{white}} v \Vert_2$ вычисляется за $O(N K)$ с численной точностью не хуже $10^{-12}$ относительно плотного обращения.

### 4.3.3. Вневыборочный скоринг, мультипликативный Exo-ACI и схемы Cal-0..Cal-5

При созревании дня $i = t - h$ мера несоответствия вычисляется строго однократно по прошлой матрице $\hat\Omega_i$:

$$
S_i = \Vert \hat\Omega_i^{-1/2} (Y_i^{\mathrm{fun}} - \bar\mu_i) \Vert_2 = \Vert M_{\mathrm{white}, i} (Y_i^{\mathrm{fun}} - \bar\mu_i) \Vert_2.
$$

После накопления не менее 30 зрелых факторных оценок (при $M_{\mathrm{eff}} \ge M_{\mathrm{burn}} = 60$) ранние шаги прогрева исключаются из пула. Обозначим усечение к отрезку как $\mathrm{clip}(x, a, b) = \min(\max(x, a), b)$.

Для опережающей реакции на шоки строится каузальный показатель $z_t^{\mathrm{exo}}$. По активным бумагам считаются средние лог-волатильности $\bar v_t = |\mathcal A_t|^{-1} \sum_{k \in \mathcal A_t} \ln \tilde\sigma_{t,k}$ и (при наличии новостей) интенсивности новостей $\bar n_t = |\mathcal A_t|^{-1} \sum_{k \in \mathcal A_t} m_{t,k}$. По прошлому окну $[t - M, t - 1]$ вычисляются усечённые отклонения:

$$
z_t^{\mathrm{vol}} = \mathrm{clip}\left(\frac{\bar v_t - \hat\mu_v(t)}{\max(\hat s_v(t), 10^{-6})}, -5, 5\right), \qquad z_t^{\mathrm{news}} = \mathrm{clip}\left(\frac{\bar n_t - \hat\mu_n(t)}{\max(\hat s_n(t), 10^{-6})}, -5, 5\right),
$$

где $\hat\mu_v(t), \hat s_v(t)$ и $\hat\mu_n(t), \hat s_n(t)$ оценены строго до дня $t - 1$ включительно. Итоговый индикатор равен $z_t^{\mathrm{exo}} = (z_t^{\mathrm{vol}} + z_t^{\mathrm{news}}) / 2$ для мультимодальных моделей. Без новостного канала он сводится к $z_t^{\mathrm{exo}} = z_t^{\mathrm{vol}}$.

На уровнях Cal-3, Cal-4 и Cal-5 работает калибровка ACI с учётом лага $h$ (Gibbs & Candès, 2021). Шаг равен $\gamma_{\mathrm{ACI}} = 0.005$, обновление идёт по ошибке $t - h + 1$:

$$
\alpha_{t+1} = \mathrm{clip}\left(\alpha_t + \gamma_{\mathrm{ACI}} (\alpha - \mathbb I[S_{t-h+1} > r_{t-h+1}]), \alpha_{\min}, \alpha_{\max}\right),
$$

а на уровне Cal-5 (Exo-ACI) дополнительно действует мультипликативное ужесточение уровня доверия ($\kappa = 0.15$):

$$
\alpha_t^{\mathrm{exo}} = \mathrm{clip}\left(\alpha_t \exp(-\kappa \max(z_t^{\mathrm{exo}}, 0)), \alpha_{\min}, \alpha_{\max}\right),
$$

на интервале $[\alpha_{\min}, \alpha_{\max}] = [10^{-3}, 0.50]$. В дискретной реализации созревший бар удовлетворяет условию $i + h \le t$. Пусть $S_{(1)} \le \dots \le S_{(m)}$ — упорядоченные оценки и $k = \min(m, \max(1, \lceil (1 - \tilde\alpha_t)(m + 1) \rceil))$. Здесь $\tilde\alpha_t = \alpha_t$ для Cal-3 и Cal-4, а $\tilde\alpha_t = \alpha_t^{\mathrm{exo}}$ для Cal-5. Cal-3 применяет квантиль $r_t^{\mathrm{CQR}} = S_{(k)}$ (Romano et al., 2019), а Cal-4 и Cal-5 — суперквантиль:

$$
r_t^{\mathrm{CVaR}} = \frac{1}{m - k + 1} \sum_{j=k}^{m} S_{(j)} \ge r_t^{\mathrm{CQR}}.
$$

Сравнение шести схем калибровки сведено в таблицу 4.1.

**Таблица 4.1.** Иерархия схем конформной калибровки Cal-0–Cal-5

| Схема | Геометрия множества | Правило радиуса | Адаптивность $\alpha_t$ | Основное свойство |
| :--- | :--- | :--- | :--- | :--- |
| Cal-0 | Гауссов эллипсоид | $\Phi^{-1}(1-\alpha)$ (1D), $\sqrt{\chi^2_{\lvert \mathcal A_t \rvert, 1-\alpha}}$ (N-D) | Статический $\alpha$ | Недопокрытие при тяжёлых хвостах |
| Cal-1 | Маргинальный короб | Потикерный CQR ($\lambda_{\mathrm{pool}} = 0.75$) на $\alpha$ | Статический $\alpha$ | Смещение отбора; совм. покрытие $\approx 0.0\text{--}0.1\%$ |
| Cal-2 | Короб Бонферрони | Потикерный CQR на $\alpha / \lvert \mathcal A_t \rvert$ | Статический $\alpha / \lvert \mathcal A_t \rvert$ | Избыточный радиус ($r_t^{\mathrm{joint}} \approx 140\text{--}149$) |
| Cal-3 | Эллипсоид CQR | Квантиль $r_t^{\mathrm{CQR}} = S_{(k)}$ | Лаг-ACI ($\gamma_{\mathrm{ACI}} = 0.005$) | Инвариантность к $w$; совм. покрытие $\approx 90\text{--}91\%$ |
| Cal-4 | Эллипсоид CVaR-CQR | Суперквантиль $r_t^{\mathrm{CVaR}}$ | Лаг-ACI ($\gamma_{\mathrm{ACI}} = 0.005$) | Учёт глубины хвоста ($r_t^{\mathrm{joint}} \approx 23.4\text{--}24.0$) |
| Cal-5 | Эллипсоид Exo-ACI | Суперквантиль $r_t^{\mathrm{CVaR}}$ на $\alpha_t^{\mathrm{exo}}$ | Лаг-ACI + $z_t^{\mathrm{exo}}$ ($\kappa = 0.15$) | Опережающее ужесточение на шоках |

---

## 4.4. Гладкий SOCP, двухрадиусная проекция и формальные гарантии покрытия

### 4.4.1. Выпуклая постановка на симплексе с ограничением концентрации

На усечённом симплексе $\Delta_N^{\mathrm{cap}}$ с эффективным порогом $w_{\max}^{\mathrm{eff}} = \max(\min(w_{\max}, 1), 1 / |\mathcal A_t|)$ при $w_{\max} = 0.05$ выполняется $N_{\mathrm{eff}} = 1 / \Vert w \Vert_2^2 \ge 20$. Векторы весов удовлетворяют $w_k = 0$ вне $\mathcal A_t$, $0 \le w_k \le w_{\max}^{\mathrm{eff}}$ и $\sum_{k \in \mathcal A_t} w_k = 1$. Для гладкости $C^\infty$ негладкий штраф $L_1$ заменён сглаживанием Шарбонье (Charbonnier et al., 1997):

$$
P_{\mathrm{turn}}(w, w_{\mathrm{prev}}) = \sum_{k=1}^{N} \left(\sqrt{(w_k - w_{\mathrm{prev}, k})^2 + \varepsilon_{\mathrm{tc}}^2} - \varepsilon_{\mathrm{tc}}\right).
$$

Решается строго выпуклая задача SOCP:

$$
w_t^* = \arg\min_{w \in \Delta_N^{\mathrm{cap}}} g_t(w; \theta), \qquad g_t(w; \theta) = -w^\top \bar\mu_t + r_t \sqrt{w^\top \hat\Omega_t w + \varepsilon_w} + \lambda_{\mathrm{tc}} P_{\mathrm{turn}}(w, w_{\mathrm{prev}}) + \frac{\lambda_{\mathrm{div}}}{2} \Vert w \Vert_2^2,
$$

где $\theta = (\bar\mu_t, F_t, d_t, r_t)$, $w_{\mathrm{prev}}$ — прошлые веса после рыночного дрейфа, $\varepsilon_w = 10^{-8}$, $\varepsilon_{\mathrm{tc}} = 10^{-4}$, $\lambda_{\mathrm{tc}} = 5 \cdot 10^{-4}$ и $\lambda_{\mathrm{div}} = 10^{-2}$.

### 4.4.2. Проекция за $O(n \log n)$, прогрев FISTA и активный метод Ньютона–Вудбери

Евклидова проекция $\Pi_{\Delta_n^{\mathrm{cap}}}(v) = \mathrm{clip}(v - \theta^*, 0, u)$ ($u = w_{\max}^{\mathrm{eff}}$, $n = |\mathcal A_t|$) решает $\sum_{j=1}^n \mathrm{clip}(v_j - \theta, 0, u) = 1$ путём сортировки $2n$ точек излома $\lbrace v_j - u, v_j \rbrace$ и бинарного поиска за $O(n \log n)$. На этапе прогрева выполняются ускоренные проксимальные шаги FISTA (Beck & Teboulle, 2009) с адаптивной константой Липшица $L_k$:

$$
w^{(k+1)} = \Pi_{\Delta_n^{\mathrm{cap}}}\left(y^{(k)} - L_k^{-1} \nabla g_t(y^{(k)})\right), \qquad t_{k+1} = \frac{1 + \sqrt{1 + 4 t_k^2}}{2}, \qquad y^{(k+1)} = w^{(k+1)} + \frac{t_k - 1}{t_{k+1}} (w^{(k+1)} - w^{(k)}).
$$

Остановка проверяется точным разрывом двойственности Франка–Вульфа (Frank & Wolfe, 1956):

$$
G_{\mathrm{FW}}(w) = \langle \nabla g_t(w), w \rangle - \min_{v \in \Delta_n^{\mathrm{cap}}} \langle \nabla g_t(w), v \rangle,
$$

вычисляемым за $O(n)$. После фиксации насыщенных границ на свободном множестве $F$ ($m = |F|$) гессиан сохраняет структуру Вудбери:

$$
H_{FF} = D_{\mathrm{diag}, F} + c_q F_F F_F^\top - \gamma_p p_F p_F^\top, \qquad p_F = F_F (F_t^\top w) + d_F \odot w_F,
$$

где $c_q = r_t / \sigma_\varepsilon$, $\gamma_p = r_t / \sigma_\varepsilon^3$ и $\sigma_\varepsilon = \sqrt{w^\top \hat\Omega_t w + \varepsilon_w}$. Обращение $H_{FF}$ требует $O(m K^2 + K^3)$ операций и достигает точности $G_{\mathrm{FW}}(w_t^*) < 10^{-9}$ за 4–16 мс на шаг при $N = 299$.

### 4.4.3. Двухрадиусная калибровка с одномерной проекцией

Адаптивное масштабирование доли рисковых активов $c_t^* \in [c_{\min}, 1]$ ($c_{\min} = 0$) распределяет капитал между $w_t^*$ и безрисковым активом. Бюджет потерь задаётся порогом $\tau_{\mathrm{risk}} = 0.035$. Формулы вычисления имеют вид:

$$
L_{\mathrm{wc}}(w_t^*) = \max\left(0, r_t \sigma_\varepsilon(w_t^*) - w_t^{*\top} \bar\mu_t\right), \qquad c_t^* = \mathrm{clip}\left(\frac{\tau_{\mathrm{risk}}}{\max(L_{\mathrm{wc}}(w_t^*), \tau_{\mathrm{risk}})}, c_{\min}, 1\right).
$$

Однако $299$-мерный совместный радиус $r_t^{\mathrm{joint}} \approx 21.5\text{--}23.7$ (растущий как $\sqrt{N}$) на порядок завышает одномерный убыток и обрушивает долю инвестирования к $c_t^* \approx 0.26$. Поэтому $r_t^{\mathrm{joint}}$ сохраняется для многомерной геометрии. Для границы портфельных потерь и доли $c_t^*$ дополнительно калибруется одномерный радиус $r_t^{\mathrm{proj}}$. Он оценивается по реализованным весам $w_i^*$. Мера несоответствия задаётся выражением:

$$
Z_i^{\mathrm{proj}} = \frac{w_i^{*\top} \bar\mu_i - w_i^{*\top} Y_i^{\mathrm{fun}}}{\sqrt{w_i^{*\top} \hat\Omega_i w_i^* + \varepsilon_w}}.
$$

Калибровка $\lbrace Z_i^{\mathrm{proj}} \rbrace$ через квантиль (Cal-3) или суперквантиль (Cal-4 и Cal-5) даёт рабочий диапазон $r_t^{\mathrm{proj}} \in [4.41, 7.88]$ при $h = 10$ и $[2.77, 6.16]$ при $h = 5$. В каноническом 5-дневном режиме для стратегии Port-3 средние значения лежат в интервале $5.31\text{--}6.26$.

### 4.4.4. Теоремы 1–2, следствие 1 и предложение 1(a)

Ниже сформулированы и доказаны основные теоретические свойства реализованного калибратора и гладкой факторной задачи SOCP. Везде явно разграничены асимптотика, конечновыборочная ширина гарантий и режим с нулевым дрейфом.

**Теорема 1 (Конечная и асимптотическая гарантия покрытия усечённого ACI с лагом $h$).**
Пусть $e_t = \mathbb I[S_t > r_t] \in \lbrace 0, 1 \rbrace$ — индикатор пробоя на шаге $t$ ($t = 1, \dots, T$). Последовательность уровней $\tilde\alpha_t$ обновляется по правилу ACI с лагом $h \ge 1$ и шагом $\gamma_{\mathrm{ACI}} > 0$ на отрезке $[\alpha_{\min}, \alpha_{\max}] = [10^{-3}, 0.50]$:

$$
\tilde\alpha_{t+1} = \mathrm{clip}\bigl(\tilde\alpha_t + \gamma_{\mathrm{ACI}}(\alpha - e_{t-h+1}), \alpha_{\min}, \alpha_{\max}\bigr).
$$

Обозначим через режим (b) рабочий усечённый вариант, а через режим (a) — неусечённую идеализацию $\tilde\alpha_{t+1} = \tilde\alpha_t + \gamma_{\mathrm{ACI}}(\alpha - e_{t-h+1})$ с начальным значением $\tilde\alpha_1 \in [0, 1]$. Пусть $K_{\mathrm{sat}, T}$ — число шагов на интервале $t = 1, \dots, T$, на которых сработало усечение к границе $[\alpha_{\min}, \alpha_{\max}]$. Тогда на произвольной детерминированной последовательности исходов верна конечновыборочная оценка:

$$
\left\lvert \frac{1}{T} \sum_{t=1}^{T} e_t - \alpha \right\rvert \le \frac{\lvert \tilde\alpha_{T+1} - \tilde\alpha_1 \rvert}{\gamma_{\mathrm{ACI}} T} + \frac{h - 1}{T} + \frac{K_{\mathrm{sat}, T} \max(\alpha, 1 - \alpha)}{T}.
$$

В частности, для рабочего режима (b) выполняется $\lvert \tilde\alpha_{T+1} - \tilde\alpha_1 \rvert \le \max(\tilde\alpha_1 - \alpha_{\min}, \alpha_{\max} - \tilde\alpha_1)$, а для неусечённого режима (a) ($K_{\mathrm{sat}, T} = 0$) выполняется асимптотическое равенство $\lim_{T \to \infty} \frac{1}{T}\sum_{t=1}^{T} e_t = \alpha$.

*Доказательство.* Запишем усечённое обновление с явной поправкой насыщения $\xi_t \in \mathbb R$:

$$
\tilde\alpha_{t+1} = \tilde\alpha_t + \gamma_{\mathrm{ACI}}(\alpha - e_{t-h+1}) + \xi_t.
$$

Если усечение на шаге $t$ не срабатывает, то $\xi_t = 0$. Если срабатывает нижнее усечение ($\tilde\alpha_t + \gamma_{\mathrm{ACI}}(\alpha - e_{t-h+1}) < \alpha_{\min}$), то в силу $\tilde\alpha_t \ge \alpha_{\min}$ обязательно $e_{t-h+1} = 1$, и

$$
0 < \xi_t = \alpha_{\min} - \tilde\alpha_t - \gamma_{\mathrm{ACI}}(\alpha - 1) \le \gamma_{\mathrm{ACI}}(1 - \alpha).
$$

Если же срабатывает верхнее усечение ($\tilde\alpha_t + \gamma_{\mathrm{ACI}}(\alpha - e_{t-h+1}) > \alpha_{\max}$), то в силу $\tilde\alpha_t \le \alpha_{\max}$ обязательно $e_{t-h+1} = 0$, откуда

$$
-\gamma_{\mathrm{ACI}}\alpha \le \xi_t = \alpha_{\max} - \tilde\alpha_t - \gamma_{\mathrm{ACI}}\alpha < 0.
$$

Следовательно, $\lvert \xi_t \rvert \le \gamma_{\mathrm{ACI}}\max(\alpha, 1 - \alpha)$ на каждом шаге насыщения, и $\left\lvert \sum_{t=1}^{T} \xi_t \right\rvert \le \gamma_{\mathrm{ACI}} K_{\mathrm{sat}, T} \max(\alpha, 1 - \alpha)$.

Просуммируем рекурсию по $t = 1, \dots, T$. Телескопическая сумма слева даёт:

$$
\tilde\alpha_{T+1} - \tilde\alpha_1 = \gamma_{\mathrm{ACI}} \sum_{t=1}^{T} (\alpha - e_{t-h+1}) + \sum_{t=1}^{T} \xi_t.
$$

Сделаем замену индекса $s = t - h + 1$, пробегающего множество $\lbrace 2 - h, \dots, T - h + 1 \rbrace$. Выделим несовпадающие краевые блоки длины ровно $h - 1$:

$$
\sum_{t=1}^{T} e_t - \sum_{s=2-h}^{T-h+1} e_s = \sum_{s=T-h+2}^{T} e_s - \sum_{s=2-h}^{0} e_s.
$$

В каждой из двух сумм справа содержится ровно $h - 1$ слагаемых из $\lbrace 0, 1 \rbrace$. Поэтому их разность не превышает $h - 1$ по модулю. Если до созревания первых исходов при $t < h$ обновление не производится, это эквивалентно $e_s = \alpha$ при $s \le 0$. Тогда остаётся лишь хвостовой блок $\sum_{s=T-h+2}^{T} (e_s - \alpha)$. Он также ограничен величиной $(h - 1)\max(\alpha, 1 - \alpha) \le h - 1$.

Подставляя эту разность в телескопическое тождество, деля обе части на $\gamma_{\mathrm{ACI}} T$ и применяя неравенство треугольника, получаем:

$$
\left\lvert \frac{1}{T} \sum_{t=1}^{T} e_t - \alpha \right\rvert \le \frac{\lvert \tilde\alpha_{T+1} - \tilde\alpha_1 \rvert}{\gamma_{\mathrm{ACI}} T} + \frac{h - 1}{T} + \frac{K_{\mathrm{sat}, T} \max(\alpha, 1 - \alpha)}{T}.
$$

Для рабочего режима (b) включение $\tilde\alpha_{T+1} \in [\alpha_{\min}, \alpha_{\max}]$ немедленно даёт $\lvert \tilde\alpha_{T+1} - \tilde\alpha_1 \rvert \le \max(\tilde\alpha_1 - \alpha_{\min}, \alpha_{\max} - \tilde\alpha_1)$.

В неусечённом режиме (a) имеем $\xi_t \equiv 0$ и $K_{\mathrm{sat}, T} = 0$. Покажем от противного, что при $\tilde\alpha_1 \in [0, 1]$ последовательность остаётся в отрезке $[-h\gamma_{\mathrm{ACI}}(1 - \alpha), 1 + h\gamma_{\mathrm{ACI}}\alpha]$ при всех $t \ge 1$. Допустим, $t^*$ — первый индекс, на котором $\tilde\alpha_{t^*} > 1 + h\gamma_{\mathrm{ACI}}\alpha$. Поскольку один шаг увеличивает $\tilde\alpha$ не более чем на $\gamma_{\mathrm{ACI}}\alpha$, выполнено $t^* > h$ и $\tilde\alpha_{t^* - h} \ge \tilde\alpha_{t^*} - h\gamma_{\mathrm{ACI}}\alpha > 1$. Тогда на шаге $t^* - h$ квантильный порог вырождается в $r_{t^* - h} = -\infty$, откуда $e_{t^* - h} = 1$. Следовательно, обновление в момент $t = t^* - 1$ (индекс $t - h + 1 = t^* - h$) строго снижает уровень: $\tilde\alpha_{t^*} = \tilde\alpha_{t^* - 1} - \gamma_{\mathrm{ACI}}(1 - \alpha) < \tilde\alpha_{t^* - 1} \le 1 + h\gamma_{\mathrm{ACI}}\alpha$, что противоречит выбору $t^*$. Симметрично, первый индекс с $\tilde\alpha_{t^*} < -h\gamma_{\mathrm{ACI}}(1 - \alpha)$ влечёт $\tilde\alpha_{t^* - h} < 0$, $r_{t^* - h} = +\infty$, $e_{t^* - h} = 0$ и строгое возрастание $\tilde\alpha_{t^*} = \tilde\alpha_{t^* - 1} + \gamma_{\mathrm{ACI}}\alpha > \tilde\alpha_{t^* - 1}$, противоречие.

Итак, в режиме (a) разность $\lvert \tilde\alpha_{T+1} - \tilde\alpha_1 \rvert \le 1 + h\gamma_{\mathrm{ACI}}$ равномерно ограничена по $T$. Переходя к пределу при $T \to \infty$, получаем $\lim_{T \to \infty} \frac{1}{T}\sum_{t=1}^{T} e_t = \alpha$. $\square$

*Численная проверка на конечной выборке.* Подставим $T = 725$, $\tilde\alpha_1 = \alpha = 0.10$, $\gamma_{\mathrm{ACI}} = 0.005$ и $h = 10$. В диапазоне $[0, 1]$ без насыщения ($K_{\mathrm{sat}, T} = 0$) оценка даёт $0.90 / (725 \cdot 0.005) + 9 / 725 = 0.2483 + 0.0124 = \mathbf{26.07}$ п.п. В усечённом режиме (b) на $[10^{-3}, 0.50]$ (и тождественно на $[0.005, 0.50]$) имеем $\max(\tilde\alpha_1 - \alpha_{\min}, \alpha_{\max} - \tilde\alpha_1) = 0.40$, поэтому при $K_{\mathrm{sat}, T} = 0$ ширина равна $0.40 / (725 \cdot 0.005) + 9 / 725 = 0.1103 + 0.0124 = \mathbf{12.28}$ п.п. (плюс $0.90 K_{\mathrm{sat}, T} / T$ при насыщении). Для сравнения, аддитивное ПИД-управление в пространстве радиуса (Angelopoulos et al., 2023; шаг 0.05) сужает разброс до $\pm 1.52\text{--}2.76$ п.п. на той же длине ряда.

**Следствие 1 (Свойства мультипликативного Exo-ACI и максимальный одношаговый сдвиг).**
В схеме Cal-5 действует правило $\alpha_t^{\mathrm{exo}} = \mathrm{clip}(\alpha_t \exp(-\kappa \max(z_t^{\mathrm{exo}}, 0)), \alpha_{\min}, \alpha_{\max})$ при $\alpha_t \in [\alpha_{\min}, \alpha_{\max}] = [10^{-3}, 0.50]$, $\kappa = 0.15$ и $z_t^{\mathrm{exo}} \in [-5, 5]$. Оно обладает тремя свойствами.
Во-первых, выполняется монотонное ужесточение $\alpha_{\min} \le \alpha_t^{\mathrm{exo}} \le \alpha_t$ с равенством при $z_t^{\mathrm{exo}} \le 0$.
Во-вторых, достижимая верхняя граница одношагового снижения равна $\Delta_{\max} = \alpha_{\max}(1 - \exp(-0.75)) = \mathbf{0.2638}$.
В-третьих, конформные радиусы не убывают и конечны: $r_t^{\mathrm{CQR}}(\alpha_t^{\mathrm{exo}}) \ge r_t^{\mathrm{CQR}}(\alpha_t)$ и $r_t^{\mathrm{CVaR}}(\alpha_t^{\mathrm{exo}}) \ge r_t^{\mathrm{CVaR}}(\alpha_t)$.

*Доказательство.* Обозначим $u_t = \max(z_t^{\mathrm{exo}}, 0)$. По построению разд. 4.3.3 величины $z_t^{\mathrm{vol}}$ и $z_t^{\mathrm{news}}$ усечены к отрезку $[-5, 5]$, поэтому их среднее $z_t^{\mathrm{exo}}$ также лежит в $[-5, 5]$, и $u_t \in [0, 5]$.

*(i)* Поскольку $\kappa > 0$ и $u_t \ge 0$, выполняется $0 < \exp(-\kappa u_t) \le 1$. Умножая на $\alpha_t \in [\alpha_{\min}, \alpha_{\max}]$, получаем $\alpha_t \exp(-\kappa u_t) \le \alpha_t \le \alpha_{\max}$. В силу неубывания $\mathrm{clip}(\cdot, \alpha_{\min}, \alpha_{\max})$ и тождества $\mathrm{clip}(\alpha_t, \alpha_{\min}, \alpha_{\max}) = \alpha_t$ имеем $\alpha_{\min} \le \alpha_t^{\mathrm{exo}} \le \alpha_t$. При $z_t^{\mathrm{exo}} \le 0$ получаем $u_t = 0$ и $\alpha_t^{\mathrm{exo}} = \alpha_t$, а при $z_t^{\mathrm{exo}} > 0$ и $\alpha_t > \alpha_{\min}$ — строгое неравенство $\alpha_t^{\mathrm{exo}} < \alpha_t$.

*(ii)* Так как аргумент $\alpha_t \exp(-\kappa u_t)$ не превосходит $\alpha_{\max}$, сработать может лишь нижнее усечение: $\alpha_t^{\mathrm{exo}} = \max(\alpha_{\min}, \alpha_t \exp(-\kappa u_t)) \ge \alpha_t \exp(-\kappa u_t)$. Поэтому одношаговое ужесточение $\Delta_t = \alpha_t - \alpha_t^{\mathrm{exo}}$ удовлетворяет цепочке оценок:

$$
0 \le \Delta_t \le \alpha_t \bigl(1 - \exp(-\kappa u_t)\bigr) \le \alpha_{\max}\bigl(1 - \exp(-5\kappa)\bigr) = 0.50\bigl(1 - \exp(-0.75)\bigr) \approx 0.2638.
$$

Эта граница точна и достижима при $\alpha_t = 0.50$ и $u_t = 5$, поскольку $\alpha_{\max}\exp(-0.75) \approx 0.2362 > \alpha_{\min} = 10^{-3}$ и нижнее усечение не активируется.

*(iii)* Из неравенства $\alpha_t^{\mathrm{exo}} \le \alpha_t$ следует монотонность индекса порядковой статистики:

$$
k(\alpha_t^{\mathrm{exo}}) = \min\bigl(m, \max(1, \lceil (1 - \alpha_t^{\mathrm{exo}})(m + 1) \rceil)\bigr) \ge k(\alpha_t).
$$

Поскольку упорядоченная выборка $S_{(1)} \le \dots \le S_{(m)}$ не убывает, квантиль $r_t^{\mathrm{CQR}} = S_{(k)}$ не убывает по $k$. Для суперквантиля $a_k = \frac{1}{m - k + 1}\sum_{j=k}^{m} S_{(j)}$ при $1 \le k \le m - 1$ имеем:

$$
a_{k+1} - a_k = \frac{1}{m - k}\sum_{j=k+1}^{m} S_{(j)} - \frac{S_{(k)} + \sum_{j=k+1}^{m} S_{(j)}}{m - k + 1} = \frac{\sum_{j=k+1}^{m} (S_{(j)} - S_{(k)})}{(m - k)(m - k + 1)} \ge 0.
$$

Отсюда следуют оба неравенства $r_t^{\mathrm{CQR}}(\alpha_t^{\mathrm{exo}}) \ge r_t^{\mathrm{CQR}}(\alpha_t)$ и $r_t^{\mathrm{CVaR}}(\alpha_t^{\mathrm{exo}}) \ge r_t^{\mathrm{CVaR}}(\alpha_t)$. Ограничение снизу $\alpha_t^{\mathrm{exo}} \ge \alpha_{\min} = 10^{-3}$ удерживает $k \le m$, поэтому на конечном пуле созревших невязок выполнено $r_t^{\mathrm{CQR}} \le r_t^{\mathrm{CVaR}} \le S_{(m)} < \infty$ (а при $m = 0$ запасное значение не превышает $\sqrt{\chi^2_{\lvert \mathcal A_t \rvert, 1 - \alpha_{\min}}} < \infty$). $\square$

**Теорема 2 (Строгая выпуклость, единственность решения SOCP, совместная гарантия и инвариантность при нулевом дрейфе).**
Пусть множество активных активов $\mathcal A_t$ непусто ($n = \lvert \mathcal A_t \rvert \ge 1$), порог концентрации $u = w_{\max}^{\mathrm{eff}} \ge 1/n$, ковариация $\hat\Omega_t = F_t F_t^\top + D_t$ построена по разд. 4.3.1, а параметры удовлетворяют $r_t > 0$, $\varepsilon_w > 0$, $\varepsilon_{\mathrm{tc}} > 0$ и $\lambda_{\mathrm{tc}}, \lambda_{\mathrm{div}} \ge 0$. Тогда:
1. Симплекс $\Delta_N^{\mathrm{cap}}$ непуст, выпукл и компактен, а сглаженная задача $\min_{w \in \Delta_N^{\mathrm{cap}}} g_t(w; \theta)$ (как и негладкая норма $\Vert \hat\Omega_t^{1/2} w \Vert_2$) строго выпукла и имеет единственное решение $w_t^*$.
2. При $r_t = r_t^{\mathrm{joint}} \in [21.5, 23.7]$ внутренняя задача $\max_{y \in \mathcal E_t} (-w^\top y)$ вогнута по $y$ на компактном строго выпуклом эллипсоиде $\mathcal E_t$, и для любого $w \in \Delta_N^{\mathrm{cap}}$, выбранного до дня $t$, на событии $Y_t^{\mathrm{fun}} \in \mathcal E_t$ одновременно выполнено $-w^\top Y_t^{\mathrm{fun}} \le -w^\top \bar\mu_t + r_t^{\mathrm{joint}}\sqrt{w^\top \hat\Omega_t w}$.
3. При нулевом дрейфе ($\bar\mu_t \equiv 0$) и отключённых штрафах ($\lambda_{\mathrm{tc}} = \lambda_{\mathrm{div}} = 0$) оптимальный вектор $w_t^*$ инвариантен к любому положительному скаляру $r_t > 0$.

*Доказательство.* Проверим утверждения последовательно.

*Шаг 1 (Свойства допустимого множества $\Delta_N^{\mathrm{cap}}$).* Множество задаётся условиями $w_k = 0$ для $k \notin \mathcal A_t$, $0 \le w_k \le u$ для $k \in \mathcal A_t$ и $\mathbf 1^\top w = 1$. Оно непусто, так как содержит равновзвешенный вектор $w_k = 1/n$ при $k \in \mathcal A_t$ и $0$ вне $\mathcal A_t$ (ибо $1/n \le u$). Оно выпукло как пересечение аффинного подпространства и замкнутых полупространств. Наконец, $\Delta_N^{\mathrm{cap}}$ замкнуто и ограничено ($\Vert w \Vert_\infty \le u \le 1$, следовательно $\Vert w \Vert_2 \le 1$), а значит компактно в $\mathbb R^N$.

*Шаг 2 (Положительная определённость $\hat\Omega_t$ и линейная независимость точек $\Delta_N^{\mathrm{cap}}$).* По построению $F_t F_t^\top \succeq 0$, а диагональная матрица $D_t = \mathrm{diag}(d_t)$ имеет строго положительные элементы $d_{t,k} = \tilde\sigma_{t,k}^2 \psi_{t,k} \ge \sigma_{\mathrm{floor}}^2 \psi_{\mathrm{floor}} > 0$ (и $\tilde\sigma_{t,k}^2 \ge \sigma_{\mathrm{floor}}^2 > 0$ вне $\mathcal A_t$). Для всякого $x \in \mathbb R^N \setminus \lbrace 0 \rbrace$ имеем $x^\top \hat\Omega_t x = \Vert F_t^\top x \Vert_2^2 + \sum_{k=1}^{N} d_{t,k} x_k^2 > 0$, так что $\hat\Omega_t \succ 0$ симметрична и положительно определена. Её единственный симметричный корень $\hat\Omega_t^{1/2} \succ 0$ обратим.

Возьмём произвольные две различные точки $w_1 \neq w_2 \in \Delta_N^{\mathrm{cap}}$. Допустим, они линейно зависимы; поскольку $w_1 \neq 0$ (так как $\mathbf 1^\top w_1 = 1$), найдётся скаляр $c \in \mathbb R$ со свойством $w_2 = c w_1$. Умножая обе части слева на $\mathbf 1^\top$, получаем

$$
1 = \mathbf 1^\top w_2 = c (\mathbf 1^\top w_1) = c,
$$

откуда $w_2 = w_1$ — противоречие. Значит, $w_1$ и $w_2$ линейно независимы. В силу обратимости $\hat\Omega_t^{1/2}$ образы $u_1 = \hat\Omega_t^{1/2} w_1$ и $u_2 = \hat\Omega_t^{1/2} w_2$ также линейно независимы.

*Шаг 3 (Строгая выпуклость и единственность $w_t^*$).* Для негладкого функционала $\phi_0(w) = \Vert \hat\Omega_t^{1/2} w \Vert_2$ и любого $\theta \in (0, 1)$ положим $a = \theta u_1$, $b = (1 - \theta) u_2$. Линейная независимость $u_1, u_2$ исключает положительную коллинеарность $a$ и $b$, поэтому по строгому неравенству Коши–Буняковского $a^\top b < \Vert a \Vert_2 \Vert b \Vert_2$. Тогда

$$
\Vert a + b \Vert_2^2 = \Vert a \Vert_2^2 + 2 a^\top b + \Vert b \Vert_2^2 < (\Vert a \Vert_2 + \Vert b \Vert_2)^2,
$$

и извлечение корня даёт строгое неравенство треугольника $\phi_0(\theta w_1 + (1 - \theta) w_2) < \theta \phi_0(w_1) + (1 - \theta) \phi_0(w_2)$.

Для сглаженного члена $\phi_\varepsilon(w) = \sqrt{w^\top \hat\Omega_t w + \varepsilon_w}$ ($\varepsilon_w > 0$) вычислим градиент и гессиан ($\sigma_\varepsilon(w) = \phi_\varepsilon(w)$):

$$
\nabla \phi_\varepsilon(w) = \frac{\hat\Omega_t w}{\sigma_\varepsilon(w)}, \qquad \nabla^2 \phi_\varepsilon(w) = \frac{1}{\sigma_\varepsilon(w)}\left(\hat\Omega_t - \frac{\hat\Omega_t w w^\top \hat\Omega_t}{\sigma_\varepsilon(w)^2}\right).
$$

Для любого ненулевого $v \in \mathbb R^N$ неравенство Коши–Буняковского для векторов $\hat\Omega_t^{1/2} v$ и $\hat\Omega_t^{1/2} w$ даёт $(v^\top \hat\Omega_t w)^2 \le (v^\top \hat\Omega_t v)(w^\top \hat\Omega_t w)$, откуда

$$
v^\top \nabla^2 \phi_\varepsilon(w) v = \frac{(v^\top \hat\Omega_t v)(w^\top \hat\Omega_t w + \varepsilon_w) - (v^\top \hat\Omega_t w)^2}{\sigma_\varepsilon(w)^3} \ge \frac{\varepsilon_w (v^\top \hat\Omega_t v)}{\sigma_\varepsilon(w)^3} > 0.
$$

Таким образом, $\nabla^2 \phi_\varepsilon(w) \succ 0$ всюду на $\mathbb R^N$, и $\phi_\varepsilon$ строго выпукла. Линейное слагаемое $-w^\top \bar\mu_t$ выпукло, сглаженный штраф Шарбонье есть сумма функций $h(z) = \sqrt{z^2 + \varepsilon_{\mathrm{tc}}^2} - \varepsilon_{\mathrm{tc}}$ с $h''(z) = \varepsilon_{\mathrm{tc}}^2 / (z^2 + \varepsilon_{\mathrm{tc}}^2)^{3/2} > 0$, а член $\frac{\lambda_{\mathrm{div}}}{2}\Vert w \Vert_2^2$ выпукл (строго при $\lambda_{\mathrm{div}} > 0$). При $r_t > 0$ целевая функция $g_t(\cdot; \theta)$ непрерывна и строго выпукла на непустом компакте $\Delta_N^{\mathrm{cap}}$. По теореме Вейерштрасса минимум достигается, а по строгой выпуклости он единствен: если бы $w_1^* \neq w_2^*$ обе минимизировали $g_t$, то $g_t(\frac{1}{2}w_1^* + \frac{1}{2}w_2^*) < g_t(w_1^*)$ давало бы противоречие.

*Шаг 4 (Совместная гарантия и инвариантность).* Для произвольных $w \in \Delta_N^{\mathrm{cap}}$ и $y \in \mathcal E_t = \lbrace y : \Vert \hat\Omega_t^{-1/2}(y - \bar\mu_t) \Vert_2 \le r_t^{\mathrm{joint}} \rbrace$ неравенство Коши–Буняковского даёт:

$$
-w^\top (y - \bar\mu_t) = -(\hat\Omega_t^{1/2} w)^\top \hat\Omega_t^{-1/2}(y - \bar\mu_t) \le \Vert \hat\Omega_t^{1/2} w \Vert_2 \Vert \hat\Omega_t^{-1/2}(y - \bar\mu_t) \Vert_2 \le r_t^{\mathrm{joint}} \sqrt{w^\top \hat\Omega_t w}.
$$

Линейная (а значит вогнутая) целевая функция $y \mapsto -w^\top y$ на компактном строго выпуклом эллипсоиде $\mathcal E_t$ единственным образом достигает этого максимума в граничной точке $y^* = \bar\mu_t - r_t^{\mathrm{joint}} \hat\Omega_t w / \sqrt{w^\top \hat\Omega_t w}$ (так как $w \neq 0$ и $\hat\Omega_t \succ 0$). Следовательно, на событии $Y_t^{\mathrm{fun}} \in \mathcal E_t$ оценка $-w^\top Y_t^{\mathrm{fun}} \le -w^\top \bar\mu_t + r_t^{\mathrm{joint}}\sqrt{w^\top \hat\Omega_t w}$ выполнена одновременно для всех $w \in \Delta_N^{\mathrm{cap}}$.

Наконец, при $\bar\mu_t \equiv 0$ и $\lambda_{\mathrm{tc}} = \lambda_{\mathrm{div}} = 0$ задача принимает вид $\min_{w \in \Delta_N^{\mathrm{cap}}} r_t \phi_\varepsilon(w)$. Умножение на любой положительный скаляр $r_t > 0$ сохраняет строгий порядок значений функции, поэтому единственный минимум $w_t^*$ не зависит от $r_t$. В тех же условиях квадратичная задача Марковица $\min_{w \in \Delta_N^{\mathrm{cap}}} \frac{\gamma_M}{2} w^\top \hat\Omega_t w$ (стратегия Port-0) эквивалентна минимизации строго возрастающей функции от $w^\top \hat\Omega_t w$. В результате стратегии Port-0, Port-1 и Port-2 формируют тождественные веса (с точностью до малого сглаживания $\varepsilon_w = 10^{-8}$), а конформная калибровка служит в них формальным сертификатом риска. $\square$

**Предложение 1(a) (Геометрическое сжатие проекционного радиуса и гарантия на портфельной границе).**
Пусть одномерная мера несоответствия определена по реализованным весам $w_t^* \in \Delta_N^{\mathrm{cap}}$ (разд. 4.4.3). Пусть радиусы $r_t^{\mathrm{proj}}$ и $r_t^{\mathrm{joint}}$ откалиброваны на одном пуле $\mathcal P_t$ мощности $m$ при общем уровне $\tilde\alpha_t$ (правилом Cal-3 или Cal-4/Cal-5). Тогда:
1. На каждом шаге $t$ выполнено поточечное неравенство $Z_t^{\mathrm{proj}}(w_t^*) \le \lvert w_t^{*\top}(Y_t^{\mathrm{fun}} - \bar\mu_t) \rvert / \sqrt{w_t^{*\top}\hat\Omega_t w_t^*} \le S_t$, а следовательно $r_t^{\mathrm{proj}} \le r_t^{\mathrm{joint}}$.
2. Применение правила ACI с лагом $h$ к индикаторам $e_t^{\mathrm{proj}} = \mathbb I[Z_t^{\mathrm{proj}}(w_t^*) > r_t^{\mathrm{proj}}]$ сохраняет конечновыборочную гарантию теоремы 1 на реализованной портфельной границе $w_t^{*\top} Y_t^{\mathrm{fun}} \ge w_t^{*\top} \bar\mu_t - r_t^{\mathrm{proj}}\sqrt{w_t^{*\top}\hat\Omega_t w_t^* + \varepsilon_w}$.
3. При ненулевом дрейфе $\bar\mu_t \neq 0$ эта граница носит лишь *апостериорный* характер для фактической траектории весов $w_i^*$ и не защищает от смещения отбора равномерно по всему симплексу $\Delta_N^{\mathrm{cap}}$.

*Доказательство.* Введём отбеленный вектор невязок $z_t = \hat\Omega_t^{-1/2}(Y_t^{\mathrm{fun}} - \bar\mu_t) \in \mathbb R^N$, так что многомерная мера несоответствия равна $S_t = \Vert z_t \Vert_2$. Поскольку $w_t^* \in \Delta_N^{\mathrm{cap}}$ отличен от нуля и $\hat\Omega_t \succ 0$, вектор $\hat\Omega_t^{1/2} w_t^*$ ненулевой и $\sqrt{w_t^{*\top}\hat\Omega_t w_t^*} = \Vert \hat\Omega_t^{1/2} w_t^* \Vert_2 > 0$.

По неравенству Коши–Буняковского для любого допустимого портфеля $w \in \Delta_N^{\mathrm{cap}}$ (в частности, при $w = w_t^*$) справедливо:

$$
\frac{\lvert w^\top (Y_t^{\mathrm{fun}} - \bar\mu_t) \rvert}{\sqrt{w^\top \hat\Omega_t w}} = \frac{\lvert (\hat\Omega_t^{1/2} w)^\top z_t \rvert}{\Vert \hat\Omega_t^{1/2} w \Vert_2} \le \frac{\Vert \hat\Omega_t^{1/2} w \Vert_2 \Vert z_t \Vert_2}{\Vert \hat\Omega_t^{1/2} w \Vert_2} = \Vert z_t \Vert_2 = S_t.
$$

Неравенство становится строгим всякий раз, когда вектор $z_t$ не коллинеарен $\hat\Omega_t^{1/2} w$ (для любого невырожденного непрерывного распределения при $N \ge 2$ это происходит с вероятностью $1$). Поскольку $\varepsilon_w > 0$ увеличивает знаменатель ($\sqrt{w_t^{*\top}\hat\Omega_t w_t^* + \varepsilon_w} > \sqrt{w_t^{*\top}\hat\Omega_t w_t^*}$), а односторонний числитель не превосходит модуля, имеем поточечное сжатие:

$$
Z_t^{\mathrm{proj}}(w_t^*) = \frac{w_t^{*\top}(\bar\mu_t - Y_t^{\mathrm{fun}})}{\sqrt{w_t^{*\top}\hat\Omega_t w_t^* + \varepsilon_w}} \le \frac{\lvert w_t^{*\top}(Y_t^{\mathrm{fun}} - \bar\mu_t) \rvert}{\sqrt{w_t^{*\top}\hat\Omega_t w_t^*}} \le S_t.
$$

Перейдём к порядковым статистикам на общем пуле $\mathcal P_t$ мощности $m$. Пусть перестановка $\pi$ упорядочивает многомерные оценки: $S_{\pi(1)} \le \dots \le S_{\pi(m)}$. Для любого $j \in \lbrace 1, \dots, m \rbrace$ и каждого $l \le j$ выполнено $Z_{\pi(l)}^{\mathrm{proj}} \le S_{\pi(l)} \le S_{\pi(j)}$. Значит, не менее $j$ элементов проекционного пула не превосходят $S_{(j)}$, откуда $Z_{(j)}^{\mathrm{proj}} \le S_{(j)}$ для всех $j = 1, \dots, m$. При общем индексе $k$ это влечёт $r_t^{\mathrm{proj}} \le r_t^{\mathrm{joint}}$ одновременно для квантиля (Cal-3) и суперквантиля (Cal-4 и Cal-5):

$$
Z_{(k)}^{\mathrm{proj}} \le S_{(k)}, \qquad \frac{1}{m - k + 1}\sum_{j=k}^{m} Z_{(j)}^{\mathrm{proj}} \le \frac{1}{m - k + 1}\sum_{j=k}^{m} S_{(j)}.
$$

Далее заметим, что условие пробоя одномерной границы $Z_t^{\mathrm{proj}}(w_t^*) > r_t^{\mathrm{proj}}$ алгебраически равносильно неравенству

$$
w_t^{*\top} Y_t^{\mathrm{fun}} < w_t^{*\top} \bar\mu_t - r_t^{\mathrm{proj}} \sqrt{w_t^{*\top}\hat\Omega_t w_t^* + \varepsilon_w}.
$$

Последовательность бинарных индикаторов $e_t^{\mathrm{proj}} = \mathbb I[Z_t^{\mathrm{proj}}(w_t^*) > r_t^{\mathrm{proj}}] \in \lbrace 0, 1 \rbrace$ удовлетворяет всем предпосылкам теоремы 1. Поэтому лаговое обновление ACI гарантирует ту же конечновыборочную и асимптотическую точность среднего покрытия на реализованной портфельной границе. При этом, поскольку оценки $Z_i^{\mathrm{proj}}$ вычислены исключительно вдоль фактически выбранных векторов $w_i^*$, переход от $S_i$ к $Z_i^{\mathrm{proj}}$ теряет равномерность по $w \in \Delta_N^{\mathrm{cap}}$. При ненулевом дрейфе $\bar\mu_t \neq 0$ это оставляет возможность смещения отбора для альтернативных портфелей, не совпадающих с $w_t^*$. $\square$

---

## 4.5. Дифференцируемый слой ККТ Вудбери и Fisher-согласованный LoRA-адаптер

### 4.5.1. Неявное дифференцирование ККТ за $O(m K^2 + K^3)$

Вместо плотных слоёв оптимизации сложности $O(N^3)$ (Amos & Kolter, 2017; Agrawal et al., 2019; Yeh et al., 2025) используется разреженное разложение по активному множеству. Активные бумаги $\mathcal A_t$ в точке $w^*$ делятся на нижнюю границу $L$, верхнюю границу $U$ и внутренний носитель $S = \lbrace j \in \mathcal A_t : 10^{-10} < w_j^* < w_{\max}^{\mathrm{eff}} - 10^{-10} \rbrace$ ($m = |S|$). При $m \ge 2$ гладкие условия стационарности и нормировки имеют вид:

$$
\nabla_{w_S} g_t(w^*; \theta) + \nu \mathbf 1_m = 0, \qquad \mathbf 1_m^\top w_S^* = 1 - |U| w_{\max}^{\mathrm{eff}}.
$$

Для входящего градиента $u = \partial \mathcal L / \partial w^*$ сопряжённая система

$$
\begin{pmatrix} H_{SS} & \mathbf 1_m \\ \mathbf 1_m^\top & 0 \end{pmatrix} \begin{pmatrix} \xi_S \\ \lambda_{\mathrm{adj}} \end{pmatrix} = \begin{pmatrix} -u_S \\ 0 \end{pmatrix}, \qquad \frac{\partial \mathcal L}{\partial \theta} = \left(\frac{\partial \nabla_{w_S} g_t(w^*; \theta)}{\partial \theta}\right)^\top \xi_S
$$

обращается формулами Вудбери и Шермана–Моррисона за $O(m K^2 + K^3)$ операций с точностью проверки конечными разностями лучше $10^{-9}$.

### 4.5.2. Адаптер LoRA с фиксированным радиусом и Fisher-согласованной внешней функцией потерь

В унифицированном протоколе (буфер 23 дня) адаптер LoRA (Hu et al., 2022) обучается на окне Val-1 при замороженной Стадии 1. Окно включает 308 баров по трём периодам и 37 активных факторных шагов при $K = 10$ ($\Vert B_t \Vert_F \approx 9.30\text{--}9.49$). Далее следует 379-дневный прогрев калибратора на Val-2. На каждом шаге $t$ для актива $k \in \mathcal A_t$ строится 4-мерный вектор признаков $h_{t,k} \in \mathbb R^4$:

$$
h_{t,k} = \left[ \mathrm{clip}\left(\frac{\hat q_{t,k}^{\mathrm{fun}}}{\tilde\sigma_{t,k}}, -10, 10\right),\ \mathrm{clip}\left(\frac{\tilde\sigma_{t,k}}{\bar\sigma_t}, 0, 10\right),\ \mathrm{clip}\left(\frac{\hat q_{t,k}^{\mathrm{hi}} - \hat q_{t,k}^{\mathrm{fun}}}{\tilde\sigma_{t,k}}, 0, 10\right),\ \mathrm{clip}\left(\frac{\hat q_{t,k}^{\mathrm{fun}} - \hat q_{t,k}^{\mathrm{lo}}}{\tilde\sigma_{t,k}}, 0, 10\right) \right]^\top,
$$

где $\bar\sigma_t$ — кросс-секционное среднее масштаба. Адаптер ранга $r = 4$ использует масштаб $\alpha_{\mathrm{LoRA}} = 4.0$, нулевую инициализацию $B_{\mathrm{LoRA}} = 0$ и ограничение шара Фробениуса $\Vert \Delta W \Vert_F \le \rho_{\mathrm{LoRA}} = 0.25$. Сдвиг $\Delta W = (\alpha_{\mathrm{LoRA}} / r) B_{\mathrm{LoRA}} A_{\mathrm{LoRA}}$ мультипликативно пересчитывает внутренний масштаб ковариации:

$$
\sigma_{t,k}^{\mathrm{eff}} = \tilde\sigma_{t,k} \exp\left(0.35 \tanh\left(e_1^\top \Delta W h_{t,k}\right)\right).
$$

Во избежание тривиального сжатия шкалы и рассогласования с внутренней задачей SOCP внешняя двухуровневая функция потерь приведена к точному Fisher-согласованному виду. Используются фиксированный (недифференцируемый) радиус $r_{t_m}$ и фиксированная базовая ковариация $\hat\Omega_{t_m,\mathrm{base}}^{\mathrm{det}}$:

$$
\mathcal L_{\mathrm{outer}}(\Delta W) = \frac{1}{|\mathcal T_{\mathrm{lora}}|} \sum_{m=1}^{|\mathcal T_{\mathrm{lora}}|} \left[ -w_m^{*\top} \mu_m^{\mathrm{tgt}} + \lambda_{\mathrm{tc}} P_{\mathrm{turn}}(w_m^*, w_{m-1}^*) + \frac{\lambda_{\mathrm{div}}}{2} \Vert w_m^* \Vert_2^2 + r_{t_m} \left((1 - \lambda_{\mathrm{real}}) \sigma_{\mathrm{base}, m} + \lambda_{\mathrm{real}} \hat r_{\mathrm{real}, m}\right) \right],
$$

где $\sigma_{\mathrm{base}, m} = \sqrt{w_m^{*\top} \hat\Omega_{t_m,\mathrm{base}}^{\mathrm{det}} w_m^* + \varepsilon_w}$, реализованная оценка риска имеет вид

$$
\hat r_{\mathrm{real}, m} = \frac{1}{2} \left( \frac{(w_m^{*\top} (Y_{t_m}^{\mathrm{fun}} - \bar\mu_{t_m}))^2}{\sigma_{\mathrm{base}, m}} + \sigma_{\mathrm{base}, m} \right),
$$

параметр смешивания равен $\lambda_{\mathrm{real}} = 0.25$. Полагается $\mu_m^{\mathrm{tgt}} = Y_{t_m}^{\mathrm{fun}}$ при адаптации среднего и $\mu_m^{\mathrm{tgt}} = 0$ при минимизации риска. Принципиальное свойство конструкции — совпадение множителя $1.0 \cdot r_{t_m}$, штрафа Шарбонье и члена $\frac{1}{2}\lambda_{\mathrm{div}}\Vert w_m^* \Vert_2^2$ с внутренней задачей SOCP. Отсюда следует согласованность Фишера: $\mathbb E[\nabla_{\Delta W} \mathcal L_{\mathrm{outer}} \mid \Delta W = 0] = 0$ при любом $\lambda_{\mathrm{real}} \in [0, 1]$, поэтому при отсутствии сигнала на Val-1 веса не смещаются.

---

## 4.6. Оценки множественного тестирования и эффективного числа испытаний

Поскольку на одном наборе данных одновременно сравниваются десятки пар «модель–режим», стандартные одиночные $p$-значения завышают уверенность. В конвейере оценки реализованы четыре строгие процедуры по матрице корреляции $C_M$ дневных избыточных доходностей пула из $M$ сравниваемых стратегий.

**1. Точный дефлированный коэффициент Шарпа DSR-BLdP (Bailey & López de Prado, 2014).**
Вместо грубого приближения Эйлера–Маскерони ожидание максимума $M$ независимых стандартных нормальных величин $E_M^{\mathrm{iid}} = \mathbb E[\max_{1 \le i \le M} Z_i]$ вычисляется численно. Для этого используется 256-точечная квадратура Гаусса–Лежандра в пространстве $\ln \Phi(z)$:

$$
E_M^{\mathrm{iid}} = M \int_{-\infty}^{\infty} z \phi(z) \Phi(z)^{M-1} \mathrm d z.
$$

Пороговый дневной коэффициент Шарпа равен $SR_0^{\mathrm{BLdP}} = s_{\mathrm{cross}} E_M^{\mathrm{iid}}$, где $s_{\mathrm{cross}}$ — разброс коэффициентов Шарпа в пуле. Статистика учитывает асимметрию $\hat\gamma_3$ и эксцесс $\hat\gamma_4$:

$$
\mathrm{DSR}_{\mathrm{BLdP}} = \Phi\left( \frac{(\widehat{SR} - SR_0^{\mathrm{BLdP}}) \sqrt{T - 1}}{\sqrt{1 - \hat\gamma_3 \widehat{SR} + \frac{1}{4}(\hat\gamma_4 - 1) \widehat{SR}^2}} \right).
$$

**2. Дефлированный Шарп при коррелированной нулевой гипотезе DSR-corr.**
Стратегии на одной панели имеют корреляцию около 0.98–0.99. Точный коррелированный нуль моделируется как $G \sim \mathcal N(0, C_M)$ методом Монте-Карло (100 000 траекторий с усечением отрицательных собственных значений). Порог $SR_0^{\mathrm{corr}} = \mathbb E[\max_{1 \le i \le M} G_i] / \sqrt{T - 1}$ подставляется в ту же формулу **без** умножения на $s_{\mathrm{cross}}$.

**3. Спектральный коэффициент участия Мёччи $N_{\mathrm{eff}}$ (Meucci, 2009).**
Число независимых траекторий в пуле измеряется отношением участия из теории случайных матриц (в отличие от приложения A.3 Bailey & López de Prado, 2014):

$$
N_{\mathrm{eff}} = \frac{\mathrm{tr}(C_M)^2}{\mathrm{tr}(C_M^2)} = \frac{(\sum_{i=1}^M \lambda_i)^2}{\sum_{i=1}^M \lambda_i^2}, \qquad \lambda_i \ge 0.
$$

При корреляции $0.985\text{--}0.991$ величина $N_{\mathrm{eff}}$ падает до $1.02\text{--}1.03$. Формально большой пул из 20–27 конфигураций несёт едва больше одной независимой ставки на рынок.

**4. Одностороннее совместное $p$-значение Романо–Вольфа $p_{\mathrm{RW}}$ (Romano & Wolf, 2005).**
Для контроля групповой ошибки (FWER) применяется стьюдентизированный блочный бутстрэп (Ledoit & Wolf, 2008; 5000 репликаций, блок 10 дней). Попарные разности проверяются двусторонним тестом Ледуа–Вольфа (Ledoit & Wolf, 2008). Пошаговая процедура сравнивает все $M$ стратегий пула с эталоном Ledoit–Wolf Min-Var (ограничение доли 5%).

---

## 4.7. Таксономия сравниваемых стратегий и классических эталонов

Для исключения асимметрии ограничений (DeMiguel et al., 2009) стратегии Port-0–Port-5 (табл. 4.2) сопоставляются с семью эталонами на окне $M = 250$ дней. Это равновзвешенный портфель $1/N$, а также паритет рисков GJR-GARCH(1,1) и EWMA-20 с барьером Спину (Spinu, 2013) и сжатой корреляцией $0.9 R + 0.1 I$. Минимум дисперсии (Ledoit & Wolf, 2004) и минимум CVaR 5% (Rockafellar & Uryasev, 2000) оценены без ограничения и с ограничением доли 5%.

**Таблица 4.2.** Последовательность стратегий Стадии 2 и классические эталоны

| Стратегия | Схема калибровки и горизонт | Оптимизация и ограничения | Экспозиция $c_t^*$ и адаптация | Роль в экспериментах |
| :--- | :--- | :--- | :--- | :--- |
| Port-0 | Cal-0, шаг $h_{\mathrm{reb}}$ | Марковиц ($\gamma_M = 5$), $w_{\max} = 5\%$ | $c_t \equiv 1$, без LoRA | Гауссов эталон без сертификата |
| Port-1 | Cal-3 (стат., $\gamma_{\mathrm{ACI}} = 0$) | SOCP, $w_{\max} = 5\%$, без штрафов | $c_t \equiv 1$, без LoRA | Статический эллипсоид |
| Port-2 | Cal-4 (лаг-ACI + CVaR) | SOCP, $w_{\max} = 5\%$, без штрафов | $c_t \equiv 1$, без LoRA | Сертификат лаг-ACI |
| Port-3 | Cal-4 (лаг-ACI + CVaR) | Гладкий SOCP ($\lambda_{\mathrm{tc}}, \lambda_{\mathrm{div}}$), $5\%$ | $c_t \equiv 1$, без LoRA | Полная экспозиция и контроль оборачиваемости |
| Port-4 | Cal-5 (Exo-ACI), агрег. $\beta = 0.85$ | Гладкий SOCP + 1D-проекция, $5\%$ | $c_t^* \in [0, 1]$ ($\tau_{\mathrm{risk}} = 0.035$) | Агрегация + бюджет риска |
| Port-3 + LoRA / Port-5 | Cal-4 / Cal-5, перекалибр. Val-2 | SOCP + слой ККТ Вудбери, $5\%$ | $c_t \equiv 1$ / $c_t^*$ + LoRA (Val-1) | Проверка двухуровневой адаптации |
| 1/N | Активная маска $\mathcal A_t$ | Равновзвешенный $1 / \lvert \mathcal A_t \rvert$ | $c_t \equiv 1$, без огр. | Эталон диверсификации (DeMiguel et al., 2009) |
| GJR-GARCH / EWMA-20 RP | Окно $M = 250$, лаг 1 | Паритет рисков (Spinu, 2013) | $c_t \equiv 1$, без огр. | Классические портфели равного риска |
| Ledoit–Wolf Min-Var | Окно $M = 250$, лаг 1 | Минимум дисперсии ($w_{\max} = 1$ и $5\%$) | $c_t \equiv 1$ | Основной ориентир сравнения ($p_{\mathrm{RW}}$) |
| Исторический Min-CVaR | Окно $M = 250$, лаг 1 | Минимум CVaR 5% ($w_{\max} = 1$ и $5\%$) | $c_t \equiv 1$ | Непараметрический хвостовой эталон |

*Примечание:* в отличие от схемы Cal-3 в таблице 4.1 (ACI с лагом $h$, $\gamma_{\mathrm{ACI}} = 0.005$), стратегия Port-1 фиксирует $\gamma_{\mathrm{ACI}} = 0$ для изоляции вклада адаптивности.

Дополнительно проверяется выбор гиперпараметров Стадии 2 на валидации Val-2 по сетке $(h_{\mathrm{reb}}, \lambda_{\mathrm{EWMA}}, K)$. Отбор ведётся строго по чистому коэффициенту Шарпа при 5 б.п. и вычете $r_{f,t}$, исключая ретроспективную подгонку.
