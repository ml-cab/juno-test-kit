@echo off
rem workspace-checkout.bat -- bring every repository of the Juno dev workspace to one branch
rem (workspace-checkout.sh elsewhere; the two behave the same).
rem
rem Usage:
rem   workspace-checkout.bat [BRANCH]
rem
rem The workspace repositories move forward on the same branch names. For each repository below,
rem the script clones it if it is missing, fetches, checks out BRANCH and fast-forwards it to the
rem remote. Without BRANCH, each repository is brought to its own default branch (the remote's HEAD).
rem
rem When BRANCH does not exist on a repository's remote, a local BRANCH is created from that
rem repository's default branch, so all repositories stay on one name; it is not pushed.
rem A repository that cannot be brought to BRANCH (uncommitted changes in the way, a local branch
rem that has diverged from the remote) is reported and left as it is; the others still proceed,
rem and the script exits 1.
rem
rem Workspace root: JUNO_WORKSPACE if set; otherwise the parent of this script's directory when the
rem script lives inside the juno-test-kit checkout; otherwise the current directory.
rem
rem Once juno-planning is in place, the workspace root is wired for Claude Code, which is started in
rem the workspace root and reads its guidance from juno-planning through three relative links:
rem   CLAUDE.md      -> juno-planning\CLAUDE.md   (the one guidance file for all repositories)
rem   .claude\rules  -> ..\juno-planning\areas    (area briefs, loaded by their paths: frontmatter)
rem   .claude\skills -> ..\juno-planning\skills   (skills)
rem A missing link is created and a link pointing elsewhere is repointed. A real file or directory at
rem one of those paths is reported and left as it is, and the script exits 1.
rem Windows creates a symbolic link only with Developer Mode on or from an elevated prompt. Without
rem either, the two directory links are made as junctions (absolute targets) and CLAUDE.md is
rem reported as an error with that hint.

setlocal EnableExtensions EnableDelayedExpansion

set "REPOS=juno juno-test-kit juno-planning juno-cookbook cab-web"
if defined JUNO_GIT_BASE (set "ORG_URL=%JUNO_GIT_BASE%") else (set "ORG_URL=git@github.com:ml-cab")

if not "%~2"=="" (
	echo usage: %~nx0 [BRANCH] 1>&2
	exit /b 2
)
set "BRANCH=%~1"

set "SCRIPT_DIR=%~dp0"
set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
for %%D in ("%SCRIPT_DIR%") do (
	set "SCRIPT_NAME=%%~nxD"
	set "SCRIPT_PARENT=%%~dpD"
)
set "ROOT=%CD%"
if /i "%SCRIPT_NAME%"=="juno-test-kit" if exist "%SCRIPT_DIR%\.git\" set "ROOT=%SCRIPT_PARENT:~0,-1%"
if defined JUNO_WORKSPACE set "ROOT=%JUNO_WORKSPACE%"
if not exist "%ROOT%\" mkdir "%ROOT%" || exit /b 2

set "FAILED="
for %%R in (%REPOS%) do (
	call :sync_repo %%R || set "FAILED=!FAILED! %%R"
)

if exist "%ROOT%\juno-planning\.git\" (
	call :link_guidance || set "FAILED=!FAILED! links"
) else (
	call :log links "ERROR: juno-planning is not checked out; guidance links not made"
	set "FAILED=!FAILED! links"
)

set "WANTED=the default branch of each repository"
if defined BRANCH set "WANTED=%BRANCH%"
if defined FAILED (
	echo Not brought to !WANTED!:!FAILED! 1>&2
	exit /b 1
)
echo Workspace ready at %ROOT% on !WANTED!.
exit /b 0

rem ---------------------------------------------------------------------------------------------

rem log NAME MESSAGE: the message is echoed through delayed expansion, so "->" is not a redirect.
:log
set "LOG_MSG=%~2"
echo [%~1] !LOG_MSG!
exit /b 0

rem sync_repo NAME
:sync_repo
set "NAME=%~1"
set "DIR=%ROOT%\%~1"

if exist "%DIR%\.git\" goto :sync_fetch
if exist "%DIR%" (
	call :log %NAME% "ERROR: %DIR% exists and is not a git repository"
	exit /b 1
)
call :log %NAME% "cloning %ORG_URL%/%NAME%.git"
git clone --quiet "%ORG_URL%/%NAME%.git" "%DIR%" || (
	call :log %NAME% "ERROR: clone failed"
	exit /b 1
)

:sync_fetch
call :log %NAME% "fetching"
git -C "%DIR%" fetch --quiet --prune origin || (
	call :log %NAME% "ERROR: fetch failed"
	exit /b 1
)

rem The remote's default branch: what the remote says HEAD is, else the remembered origin/HEAD.
set "BASE="
for /f "tokens=2" %%R in ('git -C "%DIR%" ls-remote --symref origin HEAD 2^>nul ^| findstr /b /c:"ref:"') do (
	if not defined BASE set "BASE=%%R"
)
if defined BASE set "BASE=!BASE:refs/heads/=!"
if not defined BASE (
	for /f %%R in ('git -C "%DIR%" symbolic-ref --quiet refs/remotes/origin/HEAD 2^>nul') do set "BASE=%%R"
	if defined BASE set "BASE=!BASE:refs/remotes/origin/=!"
)
if not defined BASE (
	call :log %NAME% "ERROR: cannot determine the remote's default branch"
	exit /b 1
)
if defined BRANCH (set "TARGET=%BRANCH%") else (set "TARGET=!BASE!")

set "CUR="
for /f %%B in ('git -C "%DIR%" branch --show-current') do set "CUR=%%B"
if "!CUR!"=="!TARGET!" goto :sync_ff

git -C "%DIR%" show-ref --verify --quiet "refs/heads/!TARGET!"
if not errorlevel 1 (
	git -C "%DIR%" checkout --quiet "!TARGET!" || (
		call :log %NAME% "ERROR: cannot check out !TARGET! (uncommitted changes in the way?)"
		exit /b 1
	)
	goto :sync_ff
)
git -C "%DIR%" show-ref --verify --quiet "refs/remotes/origin/!TARGET!"
if not errorlevel 1 (
	git -C "%DIR%" checkout --quiet --track "origin/!TARGET!" || (
		call :log %NAME% "ERROR: cannot check out !TARGET! (uncommitted changes in the way?)"
		exit /b 1
	)
	goto :sync_ff
)
git -C "%DIR%" checkout --quiet -b "!TARGET!" "origin/!BASE!" || (
	call :log %NAME% "ERROR: cannot create !TARGET! from origin/!BASE!"
	exit /b 1
)
call :log %NAME% "created local branch !TARGET! from origin/!BASE! (not on the remote; not pushed)"
exit /b 0

:sync_ff
git -C "%DIR%" show-ref --verify --quiet "refs/remotes/origin/!TARGET!"
if errorlevel 1 goto :sync_report
git -C "%DIR%" rev-parse --abbrev-ref --symbolic-full-name "@{u}" >nul 2>&1 || (
	git -C "%DIR%" branch --quiet --set-upstream-to="origin/!TARGET!" "!TARGET!"
)
git -C "%DIR%" merge --quiet --ff-only "origin/!TARGET!" || (
	call :log %NAME% "ERROR: !TARGET! has diverged from origin/!TARGET! (or local changes block the update); left as is"
	exit /b 1
)

:sync_report
set "DIRTY="
git -C "%DIR%" status --porcelain 2>nul | findstr /r "." >nul && set "DIRTY= (uncommitted changes present)"
set "HEAD_SHORT="
for /f %%H in ('git -C "%DIR%" rev-parse --short HEAD') do set "HEAD_SHORT=%%H"
call :log %NAME% "on !TARGET! at !HEAD_SHORT!!DIRTY!"
exit /b 0

rem link PATH TARGET KIND: makes ROOT\PATH a link to TARGET (relative to PATH's directory);
rem KIND is file or dir.
:link
set "L_REL=%~1"
set "L_TARGET=%~2"
set "L_KIND=%~3"
set "L_PATH=%ROOT%\%~1"
for %%P in ("!L_PATH!") do (
	set "L_DIR=%%~dpP"
	set "L_NAME=%%~nxP"
	set "L_ATTR=%%~aP"
)
for %%A in ("!L_DIR!!L_TARGET!") do set "L_ABS=%%~fA"
if not exist "!L_ABS!" (
	call :log links "ERROR: !L_REL! -> !L_TARGET!: target does not exist"
	exit /b 1
)
if defined L_ATTR if "!L_ATTR:l=!"=="!L_ATTR!" (
	call :log links "ERROR: !L_REL! exists and is not a symlink; left as is"
	exit /b 1
)
rem A link already: keep it when dir shows it pointing at the target, relative or absolute, else
rem replace it. findstr reads a backslash as an escape even in a literal search, hence the doubling.
set "L_FIND_REL=!L_NAME! [!L_TARGET!]"
set "L_FIND_REL=!L_FIND_REL:\=\\!"
set "L_FIND_ABS=!L_NAME! [!L_ABS!]"
set "L_FIND_ABS=!L_FIND_ABS:\=\\!"
if defined L_ATTR (
	dir /AL "!L_DIR!" 2>nul | findstr /i /l /c:"!L_FIND_REL!" /c:"!L_FIND_ABS!" >nul && (
		call :log links "!L_REL! -> !L_TARGET!"
		exit /b 0
	)
	if /i "!L_KIND!"=="dir" (rmdir "!L_PATH!") else (del /q "!L_PATH!")
	if exist "!L_PATH!" (
		call :log links "ERROR: cannot replace !L_REL!"
		exit /b 1
	)
)
if not exist "!L_DIR!" mkdir "!L_DIR!"
if /i "!L_KIND!"=="dir" (
	mklink /D "!L_PATH!" "!L_TARGET!" >nul 2>&1 && (
		call :log links "!L_REL! -> !L_TARGET! (created)"
		exit /b 0
	)
	mklink /J "!L_PATH!" "!L_ABS!" >nul 2>&1 && (
		call :log links "!L_REL! -> !L_ABS! (created as a junction)"
		exit /b 0
	)
) else (
	mklink "!L_PATH!" "!L_TARGET!" >nul 2>&1 && (
		call :log links "!L_REL! -> !L_TARGET! (created)"
		exit /b 0
	)
)
call :log links "ERROR: cannot create !L_REL! -> !L_TARGET! (a symbolic link needs Developer Mode or an elevated prompt)"
exit /b 1

rem Wires the workspace root's Claude Code guidance to juno-planning (see the header).
:link_guidance
set "LG_RC=0"
call :link "CLAUDE.md" "juno-planning\CLAUDE.md" file || set "LG_RC=1"
call :link ".claude\rules" "..\juno-planning\areas" dir || set "LG_RC=1"
call :link ".claude\skills" "..\juno-planning\skills" dir || set "LG_RC=1"
exit /b %LG_RC%
