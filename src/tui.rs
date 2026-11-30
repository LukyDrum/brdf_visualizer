use std::{
    fs,
    io::{self, Stdout},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

use crossterm::{
    event::{self, Event, KeyCode, KeyEventKind},
    execute,
    terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode},
};
use ratatui::{
    Terminal,
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout},
    style::{Color, Modifier, Style},
    widgets::{Block, Borders, List, ListItem, ListState, Paragraph},
};
use winit::event_loop::EventLoopProxy;

use crate::{app::AppEvent, loader::BrdfLoader};

struct TerminalGuard {
    terminal: Terminal<CrosstermBackend<Stdout>>,
}

impl TerminalGuard {
    fn new() -> io::Result<Self> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        execute!(stdout, EnterAlternateScreen)?;
        let backend = CrosstermBackend::new(stdout);
        let terminal = Terminal::new(backend)?;
        Ok(Self { terminal })
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(self.terminal.backend_mut(), LeaveAlternateScreen);
        let _ = self.terminal.show_cursor();
    }
}

struct MaterialEntry {
    name: String,
    path: PathBuf,
}

fn scan_materials(dir: &Path) -> Vec<MaterialEntry> {
    let mut entries: Vec<MaterialEntry> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(|res| res.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("bin"))
        .filter_map(|path| {
            let name = path.file_stem()?.to_str()?.to_owned();
            Some(MaterialEntry { name, path })
        })
        .collect();

    entries.sort_by(|a, b| a.name.cmp(&b.name));
    entries
}

pub fn spawn_tui(
    proxy: EventLoopProxy<AppEvent>,
    shutdown: Arc<AtomicBool>,
    brdf_dir: impl Into<PathBuf>,
    initial_material: &str,
) -> JoinHandle<()> {
    let brdf_dir = brdf_dir.into();
    let mut active_name = initial_material.to_owned();

    thread::spawn(move || {
        let Ok(mut guard) = TerminalGuard::new() else {
            return;
        };

        let all_materials = scan_materials(&brdf_dir);
        let mut filter = String::new();
        let mut list_state = ListState::default();
        if !all_materials.is_empty() {
            let initial_idx = all_materials
                .iter()
                .position(|m| m.name == active_name)
                .unwrap_or(0);
            list_state.select(Some(initial_idx));
        }
        let mut status_msg =
            String::from("↑/↓ or j/k: move | Enter: apply | Type: filter | Esc/q: quit");

        while !shutdown.load(Ordering::Relaxed) {
            let filter_lower = filter.to_ascii_lowercase();
            let filtered: Vec<&MaterialEntry> = all_materials
                .iter()
                .filter(|m| m.name.to_ascii_lowercase().contains(&filter_lower))
                .collect();

            if filtered.is_empty() {
                list_state.select(None);
            } else {
                let sel = list_state.selected().unwrap_or(0).min(filtered.len() - 1);
                list_state.select(Some(sel));
            }

            let _ = guard.terminal.draw(|frame| {
                let chunks = Layout::default()
                    .direction(Direction::Vertical)
                    .constraints([
                        Constraint::Length(3),
                        Constraint::Min(5),
                        Constraint::Length(3),
                    ])
                    .split(frame.area());

                let search_box = Paragraph::new(format!("Filter: {filter}_")).block(
                    Block::default()
                        .borders(Borders::ALL)
                        .title(format!("Active: {active_name}")),
                );
                frame.render_widget(search_box, chunks[0]);

                let items: Vec<ListItem> = filtered
                    .iter()
                    .map(|m| {
                        let prefix = if m.name == active_name { "* " } else { "  " };
                        ListItem::new(format!("{prefix}{}", m.name))
                    })
                    .collect();

                let list = List::new(items)
                    .block(Block::default().borders(Borders::ALL).title(format!(
                        "BRDF Materials ({}/{})",
                        filtered.len(),
                        all_materials.len()
                    )))
                    .highlight_style(
                        Style::default()
                            .bg(Color::Blue)
                            .fg(Color::White)
                            .add_modifier(Modifier::BOLD),
                    );
                frame.render_stateful_widget(list, chunks[1], &mut list_state);

                let footer = Paragraph::new(status_msg.as_str())
                    .block(Block::default().borders(Borders::ALL));
                frame.render_widget(footer, chunks[2]);
            });

            if !event::poll(Duration::from_millis(50)).unwrap_or(false) {
                continue;
            }

            let Ok(Event::Key(key)) = event::read() else {
                continue;
            };
            if key.kind != KeyEventKind::Press {
                continue;
            }

            match key.code {
                KeyCode::Esc => {
                    if !filter.is_empty() {
                        filter.clear();
                    } else {
                        let _ = proxy.send_event(AppEvent::Quit);
                        break;
                    }
                }
                KeyCode::Char('q') if filter.is_empty() => {
                    let _ = proxy.send_event(AppEvent::Quit);
                    break;
                }
                KeyCode::Up | KeyCode::Char('k')
                    if key.code == KeyCode::Up || filter.is_empty() =>
                {
                    if !filtered.is_empty() {
                        let i = list_state.selected().unwrap_or(0);
                        list_state.select(Some(i.saturating_sub(1)));
                    }
                }
                KeyCode::Down | KeyCode::Char('j')
                    if key.code == KeyCode::Down || filter.is_empty() =>
                {
                    if !filtered.is_empty() {
                        let i = list_state.selected().unwrap_or(0);
                        list_state.select(Some((i + 1).min(filtered.len() - 1)));
                    }
                }
                KeyCode::Enter => {
                    if let Some(idx) = list_state.selected()
                        && let Some(entry) = filtered.get(idx)
                    {
                        match BrdfLoader::load_from_file(&entry.path) {
                            Ok(material) => {
                                active_name = entry.name.clone();
                                status_msg = format!("Loaded {active_name}");
                                let _ = proxy.send_event(AppEvent::SetBrdf {
                                    name: active_name.clone(),
                                    material,
                                });
                            }
                            Err(err) => {
                                status_msg = format!("Error loading {}: {err}", entry.name);
                            }
                        }
                    }
                }
                KeyCode::Backspace => {
                    filter.pop();
                }
                KeyCode::Char(c) => {
                    filter.push(c);
                }
                _ => {}
            }
        }
    })
}
