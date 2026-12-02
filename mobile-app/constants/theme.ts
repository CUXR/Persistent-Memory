import { Platform } from "react-native";

const light = {
  text: "#2D302A",
  textMuted: "#62675C",
  textSubtle: "#676C61",
  background: "#FAF8F3",
  surface: "#F0EDE6",
  border: "#DED9CF",
  tint: "#506147",
  tintSoft: "#E6EBDE",
  onTint: "#FFFFFF",
  success: "#416A4D",
  successSoft: "#E3EBDD",
  warning: "#845D25",
  warningSoft: "#F4EAD3",
  danger: "#A63E33",
  dangerSoft: "#F4E3DC",
  icon: "#676C61",
  tabIconDefault: "#676C61",
  tabIconSelected: "#506147",
  skeleton: "#E5E1D8",
  lens: "#0B0F12",
  lensText: "#7CF5C4",
  lensTextMuted: "#4FA88A",
};

const dark: typeof light = {
  text: "#E8E9DF",
  textMuted: "#AFB5A7",
  textSubtle: "#A1A997",
  background: "#1D201C",
  surface: "#282D26",
  border: "#41473D",
  tint: "#BECCA9",
  tintSoft: "#303D2B",
  onTint: "#1D2418",
  success: "#A5C2A2",
  successSoft: "#293B2B",
  warning: "#E3C07A",
  warningSoft: "#3C3222",
  danger: "#EF9C8E",
  dangerSoft: "#432B25",
  icon: "#AFB5A7",
  tabIconDefault: "#AFB5A7",
  tabIconSelected: "#BECCA9",
  skeleton: "#343A30",
  lens: "#000000",
  lensText: "#7CF5C4",
  lensTextMuted: "#4FA88A",
};

export const Colors = { light, dark };
export type ThemeColors = typeof light;

export const Spacing = { xs: 4, sm: 8, md: 12, lg: 16, xl: 24, xxl: 32 } as const;
export const Radius = { sm: 6, md: 10, lg: 14, pill: 999 } as const;

export const Fonts = Platform.select({
  ios: { sans: "system-ui", display: "Georgia", mono: "ui-monospace" },
  web: { sans: "system-ui", display: "Georgia, 'Times New Roman', serif", mono: "ui-monospace, monospace" },
  default: { sans: "normal", display: "serif", mono: "monospace" },
});
