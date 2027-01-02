//! @contract: docs/design/client-contract.md (§4.1 Gate 4) & protocol/client-contract/ax_guard_cases.json,parity_matrix.json — keep Windows/macOS symmetric
//! Gate 4 native Windows 50 ms single-point `IUIAutomation` risk probe.
//!
//! Strictly local-only:
//! - Calls ONLY `ElementFromPointBuildCache` (clicks) or `GetFocusedElementBuildCache`
//!   (Enter/Space/submit keys) with `TreeScope_Element` on a dedicated MTA COM worker.
//! - Walks up at most 6 ancestor hops to inspect an enclosing dialog's title/default button.
//! - NEVER enumerates the desktop tree, NEVER reads password or editable text values,
//!   and NEVER serializes or reports UIA data to any LLM.

use std::sync::mpsc::{self, SyncSender};
use std::time::{Duration, Instant};

use freefall_client_core::ax_guard::{
    APPROVED_QUERY_BUDGET_MS, AxReadOutcome, AxTargetSnapshot, CardNodeInfo, CardRect, QUERY_BUDGET_MS,
    collect_card_context,
};
use freefall_client_core::privacy::TargetBinding;
use windows::Win32::Foundation::{HWND, LPARAM, POINT, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::{HMONITOR, MONITOR_DEFAULTTONULL, MonitorFromPoint, MonitorFromWindow};
use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance};
use windows::Win32::UI::Accessibility::{
    CUIAutomation, IUIAutomation, IUIAutomationCacheRequest, IUIAutomationElement, IUIAutomationTreeWalker,
    TreeScope_Element, UIA_AutomationIdPropertyId, UIA_BoundingRectanglePropertyId, UIA_ButtonControlTypeId,
    UIA_CheckBoxControlTypeId, UIA_ClassNamePropertyId, UIA_ComboBoxControlTypeId, UIA_ControlTypePropertyId,
    UIA_CustomControlTypeId, UIA_DataItemControlTypeId, UIA_DocumentControlTypeId, UIA_EditControlTypeId,
    UIA_GroupControlTypeId, UIA_HelpTextPropertyId, UIA_HyperlinkControlTypeId, UIA_ImageControlTypeId,
    UIA_IsDialogPropertyId, UIA_IsPasswordPropertyId, UIA_ListItemControlTypeId, UIA_MenuItemControlTypeId,
    UIA_NamePropertyId, UIA_NativeWindowHandlePropertyId, UIA_PaneControlTypeId, UIA_ProcessIdPropertyId,
    UIA_RadioButtonControlTypeId, UIA_SplitButtonControlTypeId, UIA_TabItemControlTypeId, UIA_TextControlTypeId,
    UIA_WindowControlTypeId, UIA_WindowIsModalPropertyId,
};
use windows::Win32::UI::HiDpi::{GetDpiForMonitor, MDT_EFFECTIVE_DPI};
use windows::Win32::UI::WindowsAndMessaging::{GA_ROOT, GetAncestor, GetForegroundWindow};
use windows::Win32::UI::WindowsAndMessaging::{
    GetDlgItem, GetWindowTextW, SMTO_ABORTIFHUNG, SendMessageTimeoutW, WM_USER,
};

enum ProbeReq {
    Point {
        point: POINT,
        target: Option<TargetBinding>,
        deadline: Instant,
        reply: SyncSender<AxReadOutcome>,
    },
    Focused {
        target: Option<TargetBinding>,
        deadline: Instant,
        reply: SyncSender<AxReadOutcome>,
    },
    TimedKeysFocus {
        has_space: bool,
        deadline: Instant,
        reply: SyncSender<Option<&'static str>>,
    },
}

#[derive(Default)]
pub struct WinRiskProbe {
    tx: Option<SyncSender<ProbeReq>>,
    display_spec: Option<String>,
}

impl WinRiskProbe {
    pub fn with_display(display_spec: Option<String>) -> Self {
        Self { tx: None, display_spec }
    }

    fn ensure_worker(&mut self) -> Option<&SyncSender<ProbeReq>> {
        if self.tx.is_none() {
            let (tx, rx) = mpsc::sync_channel::<ProbeReq>(4);
            let display_spec = self.display_spec.clone();
            std::thread::Builder::new()
                .name("risk-guard-uia".into())
                .spawn(move || {
                    let Ok(_com) = super::initialize_com() else { return };
                    let Ok((uia, cache)) = open() else { return };
                    for req in rx {
                        match req {
                            ProbeReq::Point {
                                point,
                                target,
                                deadline,
                                reply,
                            } => {
                                if Instant::now() >= deadline {
                                    let _ = reply.send(AxReadOutcome::TimedOut);
                                    continue;
                                }
                                let _ = reply.send(read_point(
                                    &uia,
                                    &cache,
                                    point,
                                    target,
                                    display_spec.as_deref(),
                                    deadline,
                                ));
                            }
                            ProbeReq::Focused {
                                target,
                                deadline,
                                reply,
                            } => {
                                if Instant::now() >= deadline {
                                    let _ = reply.send(AxReadOutcome::TimedOut);
                                    continue;
                                }
                                let _ =
                                    reply.send(read_focused(&uia, &cache, target, display_spec.as_deref(), deadline));
                            }
                            ProbeReq::TimedKeysFocus {
                                has_space,
                                deadline,
                                reply,
                            } => {
                                if Instant::now() >= deadline {
                                    let _ = reply.send(None);
                                    continue;
                                }
                                let _ = reply.send(read_timed_keys_focus_block(&uia, &cache, has_space));
                            }
                        }
                    }
                })
                .ok()?;
            self.tx = Some(tx);
        }
        self.tx.as_ref()
    }

    /// 50 ms bounded single-point UIA query under `(x, y)`.
    pub fn review_point(&mut self, x: f64, y: f64, target: Option<TargetBinding>) -> AxReadOutcome {
        self.review_point_with_budget(x, y, target, QUERY_BUDGET_MS)
    }

    /// Bounded single-point UIA query under `(x, y)` with caller-selected budget
    /// clamped to `QUERY_BUDGET_MS..=APPROVED_QUERY_BUDGET_MS`.
    pub fn review_point_with_budget(
        &mut self,
        x: f64,
        y: f64,
        target: Option<TargetBinding>,
        budget_ms: u64,
    ) -> AxReadOutcome {
        let Some(tx) = self.ensure_worker() else {
            return AxReadOutcome::Unavailable(-1);
        };
        let (reply, rx) = mpsc::sync_channel(1);
        let budget = Duration::from_millis(budget_ms.clamp(QUERY_BUDGET_MS, APPROVED_QUERY_BUDGET_MS));
        let req = ProbeReq::Point {
            point: POINT {
                x: x.round() as i32,
                y: y.round() as i32,
            },
            target,
            deadline: Instant::now() + budget,
            reply,
        };
        if tx.try_send(req).is_err() {
            return AxReadOutcome::TimedOut;
        }
        rx.recv_timeout(budget).unwrap_or(AxReadOutcome::TimedOut)
    }

    /// 50 ms bounded single-element UIA query for current keyboard focus.
    pub fn review_focused(&mut self, target: Option<TargetBinding>) -> AxReadOutcome {
        self.review_focused_with_budget(target, QUERY_BUDGET_MS)
    }

    /// Bounded single-element UIA query for current keyboard focus with caller-selected
    /// budget clamped to `QUERY_BUDGET_MS..=APPROVED_QUERY_BUDGET_MS`.
    pub fn review_focused_with_budget(&mut self, target: Option<TargetBinding>, budget_ms: u64) -> AxReadOutcome {
        let Some(tx) = self.ensure_worker() else {
            return AxReadOutcome::Unavailable(-1);
        };
        let (reply, rx) = mpsc::sync_channel(1);
        let budget = Duration::from_millis(budget_ms.clamp(QUERY_BUDGET_MS, APPROVED_QUERY_BUDGET_MS));
        let req = ProbeReq::Focused {
            target,
            deadline: Instant::now() + budget,
            reply,
        };
        if tx.try_send(req).is_err() {
            return AxReadOutcome::TimedOut;
        }
        rx.recv_timeout(budget).unwrap_or(AxReadOutcome::TimedOut)
    }

    /// Lightweight bounded UIA focus check for foreground `timed_keys`:
    /// blocks password fields (including browser/XAML UIA `IsPassword`),
    /// editable text fields, and clickable controls when `has_space` is true.
    pub fn check_timed_keys_focus(&mut self, has_space: bool) -> Option<&'static str> {
        let Some(tx) = self.ensure_worker() else {
            return None;
        };
        let (reply, rx) = mpsc::sync_channel(1);
        let budget = Duration::from_millis(QUERY_BUDGET_MS);
        let req = ProbeReq::TimedKeysFocus {
            has_space,
            deadline: Instant::now() + budget,
            reply,
        };
        if tx.try_send(req).is_err() {
            return None;
        }
        rx.recv_timeout(budget).ok().flatten()
    }
}

fn read_timed_keys_focus_block(
    uia: &IUIAutomation,
    cache: &IUIAutomationCacheRequest,
    has_space: bool,
) -> Option<&'static str> {
    let Ok(elem) = (unsafe { uia.GetFocusedElementBuildCache(cache) }) else {
        return None;
    };
    if unsafe { elem.CachedIsPassword() }.is_ok_and(|b| b.as_bool()) {
        return Some("post_permission_denied: timed_keys refused in password field");
    }
    let ct = unsafe { elem.CachedControlType() }.unwrap_or(UIA_ButtonControlTypeId);
    let role = control_type_role(ct);
    if matches!(role, "Edit" | "Document" | "ComboBox") {
        return Some("bad_command: timed_keys refused in editable text field");
    }
    if has_space && matches!(role, "Button" | "CheckBox" | "RadioButton" | "Link" | "MenuItem") {
        return Some("bad_command: timed_keys space refused on clickable control");
    }
    None
}

fn open() -> windows::core::Result<(IUIAutomation, IUIAutomationCacheRequest)> {
    // SAFETY: worker owns an MTA COM apartment; only caches non-secret metadata properties.
    unsafe {
        let uia: IUIAutomation = CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER)?;
        let cache = uia.CreateCacheRequest()?;
        cache.SetTreeScope(TreeScope_Element)?;
        for prop in [
            UIA_ProcessIdPropertyId,
            UIA_ControlTypePropertyId,
            UIA_IsPasswordPropertyId,
            UIA_NamePropertyId,
            UIA_HelpTextPropertyId,
            UIA_NativeWindowHandlePropertyId,
        ] {
            cache.AddProperty(prop)?;
        }
        // Optional properties may fail on older Windows builds; keep the worker alive.
        for prop in [
            UIA_AutomationIdPropertyId,
            UIA_BoundingRectanglePropertyId,
            UIA_IsDialogPropertyId,
            UIA_WindowIsModalPropertyId,
            UIA_ClassNamePropertyId,
        ] {
            let _ = cache.AddProperty(prop);
        }
        Ok((uia, cache))
    }
}

fn control_type_role(ct: windows::Win32::UI::Accessibility::UIA_CONTROLTYPE_ID) -> &'static str {
    if ct == UIA_EditControlTypeId {
        "Edit"
    } else if ct == UIA_DocumentControlTypeId {
        "Document"
    } else if ct == UIA_ComboBoxControlTypeId {
        "ComboBox"
    } else if ct == UIA_ButtonControlTypeId || ct == UIA_SplitButtonControlTypeId {
        "Button"
    } else if ct == UIA_CheckBoxControlTypeId {
        "CheckBox"
    } else if ct == UIA_RadioButtonControlTypeId {
        "RadioButton"
    } else if ct == UIA_HyperlinkControlTypeId {
        "Link"
    } else if ct == UIA_MenuItemControlTypeId {
        "MenuItem"
    } else if ct == UIA_TabItemControlTypeId {
        "TabItem"
    } else if ct == UIA_TextControlTypeId {
        "Text"
    } else if ct == UIA_ImageControlTypeId {
        "Image"
    } else if ct == UIA_GroupControlTypeId {
        "Group"
    } else if ct == UIA_ListItemControlTypeId {
        "ListItem"
    } else if ct == UIA_DataItemControlTypeId {
        "DataItem"
    } else if ct == UIA_PaneControlTypeId {
        "Pane"
    } else if ct == UIA_CustomControlTypeId {
        "Custom"
    } else if ct == UIA_WindowControlTypeId {
        "Window"
    } else {
        "Control"
    }
}

fn dpi_scale_for(point: Option<POINT>, elem: &IUIAutomationElement) -> f64 {
    // SAFETY: read-only monitor handle and effective DPI lookups.
    let hmon = unsafe {
        if let Some(p) = point {
            MonitorFromPoint(p, MONITOR_DEFAULTTONULL)
        } else if let Ok(hwnd) = elem.CachedNativeWindowHandle()
            && !hwnd.0.is_null()
        {
            MonitorFromWindow(hwnd, MONITOR_DEFAULTTONULL)
        } else {
            let front = GetForegroundWindow();
            if !front.0.is_null() {
                MonitorFromWindow(front, MONITOR_DEFAULTTONULL)
            } else {
                HMONITOR::default()
            }
        }
    };
    if hmon.0.is_null() {
        return 1.0;
    }
    let mut dpi_x = 0u32;
    let mut dpi_y = 0u32;
    // SAFETY: valid HMONITOR and writable u32 out pointers.
    if unsafe { GetDpiForMonitor(hmon, MDT_EFFECTIVE_DPI, &mut dpi_x, &mut dpi_y) }.is_ok() && dpi_x >= 96 {
        (dpi_x as f64 / 96.0).max(1.0)
    } else {
        1.0
    }
}

fn rect_to_dip(r: RECT, dpi_scale: f64) -> Option<CardRect> {
    let w_px = r.right.saturating_sub(r.left);
    let h_px = r.bottom.saturating_sub(r.top);
    if w_px <= 0 || h_px <= 0 {
        return None;
    }
    let scale = dpi_scale.max(1.0);
    Some(CardRect {
        x: r.left as f64 / scale,
        y: r.top as f64 / scale,
        width: w_px as f64 / scale,
        height: h_px as f64 / scale,
    })
}

fn cached_dip_rect(elem: &IUIAutomationElement, dpi_scale: f64) -> Option<CardRect> {
    unsafe { elem.CachedBoundingRectangle() }
        .ok()
        .and_then(|r| rect_to_dip(r, dpi_scale))
}

fn inspect_uia_card_node(elem: &IUIAutomationElement, pid: u32, dpi_scale: f64) -> Option<CardNodeInfo> {
    let el_pid = unsafe { elem.CachedProcessId() }.unwrap_or(0) as u32;
    let el_class = unsafe { elem.CachedClassName() }
        .ok()
        .map(|s| s.to_string())
        .unwrap_or_default();
    if el_class == "#32769" || (el_pid != 0 && el_pid != pid) {
        return None;
    }
    let is_password = unsafe { elem.CachedIsPassword() }.is_ok_and(|b| b.as_bool());
    let ct = unsafe { elem.CachedControlType() }.unwrap_or_default();
    let role = control_type_role(ct).to_string();
    let title = if is_password {
        String::new()
    } else {
        unsafe { elem.CachedName() }
            .ok()
            .map(|s| s.to_string().trim().to_string())
            .unwrap_or_default()
    };
    let help = if is_password {
        String::new()
    } else {
        unsafe { elem.CachedHelpText() }
            .ok()
            .map(|s| s.to_string().trim().to_string())
            .unwrap_or_default()
    };
    Some(CardNodeInfo {
        role,
        title,
        label: String::new(),
        value: String::new(),
        help,
        is_password,
        frame: cached_dip_rect(elem, dpi_scale),
    })
}

fn bounded_uia_children(
    walker: &IUIAutomationTreeWalker,
    cache: &IUIAutomationCacheRequest,
    elem: &IUIAutomationElement,
    limit: usize,
    deadline: Instant,
) -> Vec<IUIAutomationElement> {
    let mut out = Vec::new();
    if limit == 0 || Instant::now() >= deadline {
        return out;
    }
    let Ok(mut child) = (unsafe { walker.GetFirstChildElementBuildCache(elem, cache) }) else {
        return out;
    };
    for _ in 0..limit {
        if Instant::now() >= deadline {
            break;
        }
        out.push(child.clone());
        if out.len() >= limit {
            break;
        }
        match unsafe { walker.GetNextSiblingElementBuildCache(&child, cache) } {
            Ok(next) => child = next,
            Err(_) => break,
        }
    }
    out
}

fn is_actionable_child_text_type(ct: windows::Win32::UI::Accessibility::UIA_CONTROLTYPE_ID) -> bool {
    ct == UIA_ButtonControlTypeId
        || ct == UIA_HyperlinkControlTypeId
        || ct == UIA_MenuItemControlTypeId
        || ct == UIA_SplitButtonControlTypeId
}

/// Recovers visible text from up to 4 direct `Text` or `Image` child nodes of an
/// untitled actionable control (1:1 with macOS `LocalAXGuard.childActionLabel`).
fn child_action_label(
    walker: &IUIAutomationTreeWalker,
    cache: &IUIAutomationCacheRequest,
    elem: &IUIAutomationElement,
    deadline: Instant,
) -> String {
    let mut parts: Vec<String> = Vec::new();
    let Ok(mut child) = (unsafe { walker.GetFirstChildElementBuildCache(elem, cache) }) else {
        return String::new();
    };
    for _ in 0..4 {
        if Instant::now() >= deadline || parts.len() >= 2 {
            break;
        }
        let c_ct = unsafe { child.CachedControlType() }.unwrap_or_default();
        let c_pw = unsafe { child.CachedIsPassword() }.is_ok_and(|b| b.as_bool());
        if !c_pw && (c_ct == UIA_TextControlTypeId || c_ct == UIA_ImageControlTypeId) {
            let candidate = unsafe { child.CachedName() }
                .ok()
                .map(|s| s.to_string().trim().to_string())
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    unsafe { child.CachedHelpText() }
                        .ok()
                        .map(|s| s.to_string().trim().to_string())
                        .filter(|s| !s.is_empty())
                });
            if let Some(text) = candidate
                && !parts.iter().any(|p| p == &text)
            {
                parts.push(text);
            }
        }
        match unsafe { walker.GetNextSiblingElementBuildCache(&child, cache) } {
            Ok(next) => child = next,
            Err(_) => break,
        }
    }
    parts.join(" ").chars().take(80).collect()
}

fn read_point(
    uia: &IUIAutomation,
    cache: &IUIAutomationCacheRequest,
    point: POINT,
    target: Option<TargetBinding>,
    display_spec: Option<&str>,
    deadline: Instant,
) -> AxReadOutcome {
    if let Some(spec) = display_spec
        && super::input::selected_monitor_for(HWND::default(), Some(point), Some(spec)).is_none()
    {
        return AxReadOutcome::Empty;
    }
    let elem = match unsafe { uia.ElementFromPointBuildCache(point, cache) } {
        Ok(e) => e,
        Err(_) => {
            return if Instant::now() >= deadline {
                AxReadOutcome::TimedOut
            } else {
                AxReadOutcome::Empty
            };
        }
    };
    extract_snapshot(uia, cache, &elem, target, Some(point), false, deadline)
}

fn read_focused(
    uia: &IUIAutomation,
    cache: &IUIAutomationCacheRequest,
    target: Option<TargetBinding>,
    display_spec: Option<&str>,
    deadline: Instant,
) -> AxReadOutcome {
    if let Some(spec) = display_spec {
        // Strict single-screen isolation: never query UIA focus when the
        // foreground window belongs to an unshared display.
        // SAFETY: read-only foreground/root window queries.
        let front = unsafe { GetForegroundWindow() };
        if front.0.is_null() {
            return AxReadOutcome::Empty;
        }
        let root = unsafe { GetAncestor(front, GA_ROOT) };
        let window = if root.0.is_null() { front } else { root };
        if super::input::selected_monitor_for(window, None, Some(spec)).is_none() {
            return AxReadOutcome::Empty;
        }
    }
    let elem = match unsafe { uia.GetFocusedElementBuildCache(cache) } {
        Ok(e) => e,
        Err(_) => {
            return if Instant::now() >= deadline {
                AxReadOutcome::TimedOut
            } else {
                AxReadOutcome::Empty
            };
        }
    };
    extract_snapshot(uia, cache, &elem, target, None, true, deadline)
}

/// Query a native Win32 dialog's default pushbutton caption (`DM_GETDEFID`) within
/// a strict 10 ms non-blocking timeout so Enter/Return submit review matches macOS
/// `AXDefaultButton` on MessageBox / TaskDialog / DialogBox windows.
fn query_dialog_default_button(dialog_hwnd: HWND) -> String {
    if dialog_hwnd.0.is_null() {
        return String::new();
    }
    // DM_GETDEFID == WM_USER (0x0400): strictly restrict to standard Win32 #32770
    // dialog boxes so arbitrary top-level windows never receive an app-defined WM_USER.
    if super::probe::class_name(dialog_hwnd) != crate::uia::DIALOG_CLASS {
        return String::new();
    }
    const DM_GETDEFID: u32 = WM_USER;
    const DC_HASDEFID: usize = 0x534B;
    let mut res: usize = 0;
    // SAFETY: read-only dialog query with 10 ms timeout and SMTO_ABORTIFHUNG.
    let ok = unsafe {
        SendMessageTimeoutW(
            dialog_hwnd,
            DM_GETDEFID,
            WPARAM(0),
            LPARAM(0),
            SMTO_ABORTIFHUNG,
            10,
            Some(&mut res),
        )
    };
    if ok.0 == 0 || ((res >> 16) & 0xFFFF) != DC_HASDEFID {
        return String::new();
    }
    let ctrl_id = (res & 0xFFFF) as i32;
    if ctrl_id <= 0 {
        return String::new();
    }
    let Ok(btn_hwnd) = (unsafe { GetDlgItem(Some(dialog_hwnd), ctrl_id) }) else {
        return String::new();
    };
    let mut buf = [0u16; 128];
    let len = unsafe { GetWindowTextW(btn_hwnd, &mut buf) };
    if len <= 0 {
        return String::new();
    }
    String::from_utf16_lossy(&buf[..len as usize])
        .replace('&', "")
        .trim()
        .chars()
        .take(80)
        .collect()
}

fn extract_snapshot(
    uia: &IUIAutomation,
    cache: &IUIAutomationCacheRequest,
    elem: &IUIAutomationElement,
    target: Option<TargetBinding>,
    point: Option<POINT>,
    include_default_button: bool,
    deadline: Instant,
) -> AxReadOutcome {
    let pid = unsafe { elem.CachedProcessId() }.unwrap_or(0) as u32;
    if pid == 0 {
        return AxReadOutcome::Empty;
    }
    if let Some(bound) = target
        && pid != bound.pid
    {
        return AxReadOutcome::Empty;
    }
    if unsafe { elem.CachedIsPassword() }.is_ok_and(|b| b.as_bool()) {
        return AxReadOutcome::Empty;
    }
    let ct = unsafe { elem.CachedControlType() }.unwrap_or(UIA_ButtonControlTypeId);
    let role = control_type_role(ct).to_string();
    let title = unsafe { elem.CachedName() }
        .ok()
        .map(|s| s.to_string().trim().to_string())
        .unwrap_or_default();
    let help = unsafe { elem.CachedHelpText() }
        .ok()
        .map(|s| s.to_string().trim().to_string())
        .unwrap_or_default();
    let identifier = unsafe { elem.CachedAutomationId() }
        .ok()
        .map(|s| s.to_string().trim().to_string())
        .unwrap_or_default();
    let mut label = String::new();

    if Instant::now() >= deadline && title.is_empty() && help.is_empty() && identifier.is_empty() {
        return AxReadOutcome::TimedOut;
    }

    let walker = (Instant::now() < deadline)
        .then(|| unsafe { uia.ControlViewWalker() }.ok())
        .flatten();

    if let Some(ref w) = walker
        && is_actionable_child_text_type(ct)
        && title.is_empty()
        && help.is_empty()
    {
        label = child_action_label(w, cache, elem, deadline);
    }

    // Walk up at most 8 parents to capture an enclosing dialog title/default button
    // or top-level window title (1:1 with macOS `LocalAXGuard.enclosingDialogContext`).
    let mut dialog = String::new();
    let mut default_button = String::new();
    let mut window_title = String::new();
    if Instant::now() < deadline
        && let Some(ref walker) = walker
    {
        let mut cur = elem.clone();
        for _ in 0..8 {
            if Instant::now() >= deadline {
                break;
            }
            let Ok(parent) = (unsafe { walker.GetParentElementBuildCache(&cur, cache) }) else {
                break;
            };
            let p_pid = unsafe { parent.CachedProcessId() }.unwrap_or(0) as u32;
            let p_class = unsafe { parent.CachedClassName() }
                .ok()
                .map(|s| s.to_string())
                .unwrap_or_default();
            if p_class == "#32769" || (p_pid != 0 && p_pid != pid) {
                break;
            }
            let p_ct = unsafe { parent.CachedControlType() }.unwrap_or_default();
            let is_dialog_prop = unsafe { parent.GetCachedPropertyValue(UIA_IsDialogPropertyId) }
                .ok()
                .and_then(|v| bool::try_from(&v).ok())
                .unwrap_or(false);
            let is_modal = unsafe { parent.GetCachedPropertyValue(UIA_WindowIsModalPropertyId) }
                .ok()
                .and_then(|v| bool::try_from(&v).ok())
                .unwrap_or(false);
            let is_dialog =
                is_dialog_prop || is_modal || (p_ct == UIA_WindowControlTypeId && p_class == crate::uia::DIALOG_CLASS);
            if is_dialog || p_ct == UIA_WindowControlTypeId {
                let p_name = unsafe { parent.CachedName() }
                    .ok()
                    .map(|s| s.to_string().trim().to_string())
                    .unwrap_or_default();
                if is_dialog {
                    let mut parts: Vec<String> = Vec::new();
                    if !p_name.is_empty() {
                        parts.push(p_name);
                    }
                    // Collect up to 3 non-password static text body lines (scanning at most 8 children).
                    if Instant::now() < deadline
                        && let Ok(mut child) = (unsafe { walker.GetFirstChildElementBuildCache(&parent, cache) })
                    {
                        for _ in 0..8 {
                            if Instant::now() >= deadline || parts.len() >= 4 {
                                break;
                            }
                            let c_ct = unsafe { child.CachedControlType() }.unwrap_or_default();
                            let c_pw = unsafe { child.CachedIsPassword() }.is_ok_and(|b| b.as_bool());
                            if c_ct == UIA_TextControlTypeId && !c_pw {
                                let text = unsafe { child.CachedName() }
                                    .ok()
                                    .map(|s| s.to_string().trim().to_string())
                                    .unwrap_or_default();
                                if !text.is_empty() && !parts.iter().any(|p| p == &text) {
                                    parts.push(text);
                                }
                            }
                            match unsafe { walker.GetNextSiblingElementBuildCache(&child, cache) } {
                                Ok(next) => child = next,
                                Err(_) => break,
                            }
                        }
                    }
                    if !parts.is_empty() {
                        dialog = parts.join(" ").chars().take(120).collect();
                    }
                    if include_default_button
                        && Instant::now() < deadline
                        && let Ok(hwnd) = (unsafe { parent.CachedNativeWindowHandle() })
                    {
                        default_button = query_dialog_default_button(hwnd);
                    }
                    break;
                } else if !p_name.is_empty() {
                    window_title = p_name.chars().take(120).collect();
                    break;
                }
            }
            cur = parent;
        }
    }

    let mut snap = AxTargetSnapshot {
        role,
        title,
        label,
        value: String::new(), // Never read user-entered field values.
        help,
        identifier,
        dialog,
        default_button,
        card_context: String::new(),
    };
    if snap.dialog.is_empty() && !window_title.is_empty() {
        snap.dialog = freefall_client_core::ax_guard::high_risk_window_context(&snap, &window_title);
    }
    if Instant::now() < deadline
        && let Some(ref walker) = walker
    {
        let dpi_scale = dpi_scale_for(point, elem);
        let dip_point = point.map(|p| (p.x as f64 / dpi_scale, p.y as f64 / dpi_scale));
        let root_info = CardNodeInfo {
            role: snap.role.clone(),
            title: snap.title.clone(),
            label: snap.label.clone(),
            value: String::new(),
            help: snap.help.clone(),
            is_password: false,
            frame: cached_dip_rect(elem, dpi_scale),
        };
        let card_context = collect_card_context(
            elem.clone(),
            &root_info,
            &snap,
            dip_point,
            || Instant::now() < deadline,
            |node| inspect_uia_card_node(node, pid, dpi_scale),
            |node| {
                if Instant::now() >= deadline {
                    return None;
                }
                let parent = unsafe { walker.GetParentElementBuildCache(node, cache) }.ok()?;
                let p_pid = unsafe { parent.CachedProcessId() }.unwrap_or(0) as u32;
                let p_class = unsafe { parent.CachedClassName() }
                    .ok()
                    .map(|s| s.to_string())
                    .unwrap_or_default();
                if p_class == "#32769" || (p_pid != 0 && p_pid != pid) {
                    return None;
                }
                Some(parent)
            },
            |node, limit| bounded_uia_children(walker, cache, node, limit, deadline),
            |a, b| unsafe { uia.CompareElements(a, b) }.is_ok_and(|v| v.as_bool()),
        );
        snap.card_context = card_context;
    }
    if Instant::now() >= deadline
        && snap.dialog.is_empty()
        && snap.default_button.is_empty()
        && snap.card_context.is_empty()
        && freefall_client_core::ax_guard::is_generic_or_empty(Some(&snap), include_default_button)
    {
        return AxReadOutcome::TimedOut;
    }
    AxReadOutcome::Resolved(snap)
}
