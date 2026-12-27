"""Interface themes: two palettes of our own and the ones that come with Gradio, all in light and dark.

style.css only uses the variables listed in ROLES, so every theme has to define them. Gradio's own controls
take their colours from the theme tokens.
"""
from functools import lru_cache
import json
import re
import uuid

import gradio as gr

FONTS = dict(font=["Segoe UI", "Helvetica Neue", "Arial", "sans-serif"], font_mono=["Consolas", "monospace"])
ROLES = ("page sheet cell field ink quiet line edge accent hover tint tint_ink off off_ink amber warn_bg warn_ink "
         "console console_ink frame").split()
OWN = {
    "dracula": ("Drácula azul", dict(
        page="#e4e9f6", sheet="#ffffff", cell="#f0f3fc", field="#ffffff", ink="#282a36", quiet="#4b5475",
        line="#c5cde6", edge="#7a86ad", accent="#2b5bc7", hover="#e2e9fb", tint="#d5e1fc", tint_ink="#1b3a86",
        off="#e6eaf5", off_ink="#525b7a", amber="#94430c", warn_bg="#fdecdc", warn_ink="#7a3706",
        console="#282a36", console_ink="#f8f8f2", button="#2b5bc7", button_hover="#2049a5", button_ink="#ffffff",
    ), dict(
        page="#232738", sheet="#2d3249", cell="#363c57", field="#272b40", ink="#f8f8f2", quiet="#bcc5e2",
        line="#4b5476", edge="#8490b8", accent="#8fc7ff", hover="#414a6c", tint="#3d5183", tint_ink="#f8f8f2",
        off="#383e57", off_ink="#aab3d0", amber="#ffb86c", warn_bg="#4b3d3f", warn_ink="#ffd3a3",
        console="#1b1e2e", console_ink="#e9f3ff", button="#8fc7ff", button_hover="#b3d9ff", button_ink="#171c30",
    )),
    "bosque": ("Bosque", dict(
        page="#dce7e1", sheet="#ffffff", cell="#eef4f1", field="#ffffff", ink="#14211c", quiet="#475851",
        line="#b9c7c0", edge="#7b8d84", accent="#0f6b52", hover="#e3eee9", tint="#d6ebe2", tint_ink="#083b2e",
        off="#e4ebe7", off_ink="#4c5e56", amber="#8f4309", warn_bg="#fdeedd", warn_ink="#7a3706",
        console="#14211c", console_ink="#e6f5ee", button="#0f6b52", button_hover="#0a4a39", button_ink="#ffffff",
    ), dict(
        page="#1b2a25", sheet="#243730", cell="#2d443b", field="#1f302a", ink="#eff8f3", quiet="#b4c9bf",
        line="#40594f", edge="#7d998d", accent="#7fe0bd", hover="#36524a", tint="#2f6452", tint_ink="#effaf5",
        off="#2f443c", off_ink="#a7bcb2", amber="#ffbe7d", warn_bg="#4a3c2c", warn_ink="#ffd6a8",
        console="#13201b", console_ink="#e6f5ee", button="#7fe0bd", button_hover="#a9ecd3", button_ink="#0c2a21",
    )),
}
GRADIO = "Default Base Soft Monochrome Glass Origin Citrus Ocean Ember Neon Cyberpunk Mario".split()
DEFAULT = {"theme": "dracula", "mode": "auto", "open": []}


def _variables(light, dark):
    def block(selector, roles, scheme):
        return (selector + "{" + "".join(f"--{r.replace('_', '-')}:{roles[r]};" for r in ROLES) + f"color-scheme:{scheme}}}")
    return block(":root", light, "light") + "\n" + block(":root.dark,:root .dark", dark, "dark")


def _put(theme, **tokens):
    """Base.set() returns some tokens to their defaults when it does not receive them."""
    for name, value in tokens.items():
        if not hasattr(theme, name.removesuffix("_dark")):
            raise AttributeError(name)
        setattr(theme, name, value)


def _layout(theme):
    """The sheets of style.css already group the fields: blocks have no box of their own in any theme."""
    _put(theme, block_background_fill="transparent", block_background_fill_dark="transparent", block_border_width="0px",
              block_border_width_dark="0px", block_shadow="none", block_shadow_dark="none", block_padding="0px",
              block_label_text_weight="600", block_title_text_weight="600", block_info_text_size="13px",
              button_border_width="1px", button_border_width_dark="1px", checkbox_border_width="2px",
              checkbox_border_width_dark="2px", input_border_width="1px", input_border_width_dark="1px")
    return theme


def _own(light, dark):
    light, dark = {**light, "frame": "transparent"}, {**dark, "frame": "transparent"}
    theme = gr.themes.Base(radius_size="sm", **FONTS)
    # Token of Gradio -> role of the palette.
    tokens = dict(
        body_background_fill="page", body_text_color="ink", body_text_color_subdued="quiet",
        background_fill_primary="sheet", background_fill_secondary="cell", border_color_primary="line",
        border_color_accent="accent", color_accent="accent", color_accent_soft="tint",
        block_label_text_color="ink", block_label_background_fill="sheet", block_title_text_color="ink", block_info_text_color="quiet",
        input_background_fill="field", input_background_fill_focus="field", input_border_color="edge",
        input_border_color_focus="accent", input_placeholder_color="quiet",
        checkbox_background_color="field", checkbox_background_color_hover="hover", checkbox_background_color_focus="field",
        checkbox_background_color_selected="button", checkbox_border_color="edge", checkbox_border_color_hover="accent",
        checkbox_border_color_focus="accent", checkbox_border_color_selected="button",
        checkbox_label_background_fill="field", checkbox_label_background_fill_hover="hover",
        checkbox_label_background_fill_selected="tint", checkbox_label_border_color="edge",
        checkbox_label_border_color_selected="accent", checkbox_label_text_color="ink", checkbox_label_text_color_selected="tint_ink",
        button_primary_background_fill="button", button_primary_background_fill_hover="button_hover",
        button_primary_text_color="button_ink", button_primary_text_color_hover="button_ink", button_primary_border_color="button",
        button_primary_border_color_hover="button_hover",
        button_secondary_background_fill="field", button_secondary_background_fill_hover="hover",
        button_secondary_text_color="ink", button_secondary_text_color_hover="ink", button_secondary_border_color="edge",
        button_secondary_border_color_hover="accent", link_text_color="accent", link_text_color_hover="accent",
        link_text_color_visited="accent", link_text_color_active="accent", slider_color="accent",
        table_text_color="ink", code_background_fill="cell", stat_background_fill="tint",
    )
    for token, role in tokens.items():
        _put(theme, **{token: light[role], token + "_dark": dark[role]})
    _put(theme, input_shadow="none", input_shadow_dark="none", input_shadow_focus=f"0 0 0 3px {light['tint']}",
              input_shadow_focus_dark=f"0 0 0 3px {dark['tint']}")
    # The tick follows the text of the main button: white on a pale blue box could not be seen.
    tick = ("url(\"data:image/svg+xml,%3csvg viewBox='0 0 16 16' fill='{}' xmlns='http://www.w3.org/2000/svg'%3e%3cpath d="
            "'M12.207 4.793a1 1 0 010 1.414l-5 5a1 1 0 01-1.414 0l-2-2a1 1 0 011.414-1.414L6.5 9.086l4.293-4.293a1 1 0 011.414 0z'/%3e%3c/svg%3e\")")
    _put(theme, checkbox_check=tick.format(light["button_ink"].replace("#", "%23")),
              radio_circle=f"radial-gradient({light['button_ink']} 34%,transparent 38%)")
    _layout(theme)
    theme.checkbox_check_dark = tick.format(dark["button_ink"].replace("#", "%23"))
    theme.radio_circle_dark = f"radial-gradient({dark['button_ink']} 34%,transparent 38%)"
    theme.custom_css = _variables(light, dark)
    return theme


def _is_dark(color):
    match = re.fullmatch(r"#([0-9a-fA-F]{6})", color.strip())
    if not match:
        return color.strip() == "black"
    red, green, blue = (int(match[1][i:i + 2], 16) for i in (0, 2, 4))
    return .299 * red + .587 * green + .114 * blue < 128


def _gradio(name):
    """A Gradio theme with its own colours and fonts, adapted to this layout and with readable help texts."""
    theme = getattr(gr.themes, name)(**(FONTS if name == "Mario" else {}))  # Its pixel font does not fit in the fields.
    theme.custom_css = ""
    roles = []
    for suffix in ("", "_dark"):
        dark = _is_dark(theme._get_computed_value("background_fill_primary" + suffix))
        near, strong = ("300", "300") if dark else ("600", "700")
        quiet = f"*neutral_{near}"
        if name == "Mario" and not suffix:
            quiet = "*neutral_800"
        _put(theme, **{key + suffix: quiet for key in ("body_text_color_subdued", "block_info_text_color", "input_placeholder_color")})
        _put(theme, **{key + suffix: "*body_text_color" for key in ("block_title_text_color", "block_label_text_color")})
        # White text on a pale button (orange, fuchsia…) needs a deeper shade of the same colour.
        fill = "button_primary_background_fill" + suffix
        if theme._get_computed_value("button_primary_text_color" + suffix) == "white" and theme._get_computed_value(fill).startswith("#"):
            _put(theme, **{fill: "*primary_700", "button_primary_background_fill_hover" + suffix: "*primary_800"})
        mix = "color-mix(in srgb,{} {}%,var(--background-fill-primary))".format
        _put(theme, **{"checkbox_label_background_fill_selected" + suffix: mix("var(--primary-500)", 24),
                       "checkbox_label_text_color_selected" + suffix: "*body_text_color"})
        roles.append(dict(
            page="var(--body-background-fill)", sheet="var(--background-fill-primary)", cell="var(--background-fill-secondary)",
            field="var(--background-fill-primary)", ink="var(--body-text-color)", quiet="var(--body-text-color-subdued)",
            line=mix("var(--body-text-color)", 20), edge=mix("var(--body-text-color)", 55),
            accent="var(--body-text-color)" if name == "Mario" and not suffix else f"var(--primary-{strong})",
            hover=mix("var(--primary-500)", 12), tint=mix("var(--primary-500)", 24), tint_ink="var(--body-text-color)",
            off=mix("var(--body-text-color)", 9), off_ink="var(--body-text-color-subdued)",
            amber="#ffb86c" if dark else "#6b2c00" if name == "Mario" else "#8f4309",
            warn_bg="#4a3a30" if dark else "#fdeedd", warn_ink="#ffd3a3" if dark else "#7a3706",
            console="#1b1e2e", console_ink="#e9f3ff", frame=mix("var(--body-text-color)", 14)))
    _layout(theme)
    theme.custom_css = _variables(*roles)
    return theme


@lru_cache(maxsize=None)
def make(name):
    if name in OWN:
        return _own(*OWN[name][1:])
    if name in GRADIO:
        return _gradio(name)
    raise ValueError("Tema desconocido.")


def css(name):
    return make(name)._get_theme_css()


LOGIN = """
.gradio-container:has(.login-brand){max-width:none!important;padding:0!important}
.gradio-container:has(.login-brand),gradio-app:has(.login-brand){background:transparent!important}
body:has(.login-brand){min-height:100dvh;background:var(--page)!important}
.wrap:has(>* .login-brand){margin:0!important;min-height:100dvh;padding:24px 16px;box-sizing:border-box;background:transparent!important}
.wrap:has(>* .login-brand)>*{flex:0 0 auto!important;width:min(420px,100%)!important;min-width:0!important;padding:34px 32px 32px!important;box-sizing:border-box;
 background:var(--sheet)!important;border:1px solid var(--line)!important;border-radius:20px!important;box-shadow:0 24px 60px #0b10242e!important}
.wrap:has(>* .login-brand) h2{display:none}
.auth:has(.login-brand){margin:0 0 20px!important;text-align:center}
.login-brand{display:flex;align-items:center;justify-content:center;gap:12px;font-size:25px;letter-spacing:-.6px;color:var(--ink)}
.login-brand svg{color:var(--accent)}.login-brand .brand-a{fill:var(--sheet)}
.login-hint{display:block;margin-top:10px;font-size:15px;line-height:1.5;color:var(--quiet)}
.wrap:has(>* .login-brand) .form{border:0!important;background:transparent!important;box-shadow:none!important;gap:16px!important;overflow:visible!important}
.wrap:has(>* .login-brand) input{min-height:46px;font-size:16px!important;border-radius:10px!important}
.wrap:has(>* .login-brand) button.lg{margin-top:20px;min-height:48px;font-size:16px;font-weight:600;border-radius:10px!important;transition:background-color .2s,transform .2s}
.wrap:has(>* .login-brand) button.lg:active{transform:scale(.98)}
.wrap:has(>* .login-brand) .creds{padding:10px 12px;margin:0 0 16px!important;border-radius:10px;background:var(--warn-bg);color:var(--warn-ink)!important;text-align:center}
"""


def login_css(look):
    """The theme for the access page, where the chosen mode cannot be applied with settings.js."""
    dark = r":root\.dark, ?:root \.dark ?\{"
    text = css(look["theme"])
    if look["mode"] == "dark":
        text = re.sub(dark, ":root,:root.dark,:root .dark{", text)
    elif look["mode"] == "light":
        text = re.sub(dark, ":root.unused{", text)
    return text + LOGIN


@lru_cache(maxsize=None)
def catalog():
    """What the settings window needs to draw a sample of each theme."""
    found = []
    for name in [*OWN, *GRADIO]:
        theme, samples = make(name), []
        for suffix in ("", "_dark"):
            samples.append([theme._get_computed_value(token + suffix) for token in
                            ("body_background_fill", "background_fill_secondary", "button_primary_background_fill", "body_text_color")])
        found.append(dict(id=name, name=OWN[name][0] if name in OWN else name, own=name in OWN, light=samples[0], dark=samples[1]))
    return found


class Look:
    """Theme, mode and open sections. It is a small file, so the choice survives a new Colab machine."""

    def __init__(self, path):
        self.path = path

    def read(self):
        try:
            return self.check(json.loads(self.path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError, AttributeError):
            return dict(DEFAULT)

    @staticmethod
    def check(value):
        look = {key: value.get(key, DEFAULT[key]) for key in DEFAULT}
        if look["theme"] not in OWN and look["theme"] not in GRADIO:
            raise ValueError("Tema desconocido.")
        if look["mode"] not in ("auto", "light", "dark") or not isinstance(look["open"], list):
            raise ValueError("Preferencias no válidas.")
        look["open"] = [name for name in ("picker", "advanced") if name in look["open"]]
        return look

    def save(self, value):
        look = self.check(value)
        if self.path.is_symlink():
            raise ValueError("El archivo de preferencias no puede ser un enlace.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps(look), encoding="utf-8")
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)
        return look
