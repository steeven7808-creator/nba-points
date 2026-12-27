# 01 数据抓取

## 目标
下载 21-22 到 25-26 五个赛季的 NBA 常规赛球员单场记录，缓存到本地。

## 要求
- 用 nba_api 的 LeagueGameLog（球员级别，Regular Season），每个赛季请求一次
- 每个赛季存一个 CSV，放在 data/raw/，已存在就不重复下载
- 请求之间加间隔，失败时重试，重试仍失败就报错退出
- 保留接口返回的所有列，不修改原始数据
- GAME_ID 按字符串读写，不能丢掉开头的 0
- data/ 加入 .gitignore

## 必须有的字段
- 标识：PLAYER_ID, PLAYER_NAME, TEAM_ID, TEAM_ABBREVIATION, GAME_ID, GAME_DATE
- 主客场和对手：MATCHUP（"vs." 是主场，"@" 是客场）
- 胜负：WL
- 球员状态：MIN, PTS, FGM, FGA, FG3M, FG3A, FTM, FTA, REB, AST, TOV

## 验收标准（写成 pytest，每个赛季都检查）
1. 必须有的字段全部存在
2. 共 30 支球队，每队 82 场，全联盟 1230 场
3. 每场比赛正好 2 支球队，一胜一负，一主一客
4. 同一个 PLAYER_ID 和 GAME_ID 的组合只出现一行
5. 每行都满足 PTS = 2*FGM + FG3M + FTM
6. GAME_DATE 能解析成日期，并且落在该赛季范围内
7. 第二次运行时不发出任何网络请求

任何一条不通过，就停下来报告具体是哪些行，不要修改测试或数据来让它通过。

## 不要做
- 不计算特征，不做归一化，不划分数据集
- 不删除、不填充、不去重任何数据
- 不写 API 和网页
- 不添加需求之外的依赖
- 不自动提交 git
EOF