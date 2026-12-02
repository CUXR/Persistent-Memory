import React from "react";
import { Pressable, ScrollView, StyleSheet } from "react-native";

import { AppText } from "@/components/app-text";
import { Radius, Spacing } from "@/constants/theme";
import { useTheme } from "@/hooks/use-theme";

type Appearance = "filled" | "quiet";

export function Chip({ label, selected, onPress, appearance = "filled" }: { label: string; selected: boolean; onPress: () => void; appearance?: Appearance }) {
  const colors = useTheme();
  const quiet = appearance === "quiet";
  const textColor = quiet
    ? selected ? colors.tint : colors.textMuted
    : selected ? colors.onTint : colors.text;
  return (
    <Pressable
      accessibilityRole="radio"
      accessibilityState={{ checked: selected }}
      onPress={onPress}
      style={({ pressed }) => [
        styles.chip,
        quiet ? [styles.quiet, { backgroundColor: pressed ? colors.surface : "transparent", borderBottomColor: selected ? colors.tint : "transparent" }] :
          { backgroundColor: selected ? colors.tint : pressed ? colors.border : colors.surface },
      ]}
    >
      <AppText variant="caption" style={[styles.label, { color: textColor, fontWeight: quiet && !selected ? "400" : "600" }]}>
        {label}
      </AppText>
    </Pressable>
  );
}

export function ChipRow<T extends string>({
  options,
  value,
  onChange,
  inset = true,
  appearance = "filled",
}: {
  options: { value: T; label: string }[];
  value: T;
  onChange: (value: T) => void;
  inset?: boolean;
  appearance?: Appearance;
}) {
  return (
    <ScrollView
      horizontal
      showsHorizontalScrollIndicator={false}
      accessibilityRole="radiogroup"
      contentContainerStyle={[styles.row, inset && styles.inset]}
    >
      {options.map((o) => (
        <Chip key={o.value} label={o.label} selected={o.value === value} appearance={appearance} onPress={() => onChange(o.value)} />
      ))}
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  chip: { paddingHorizontal: Spacing.md, paddingVertical: 6, borderRadius: Radius.pill },
  quiet: { minHeight: 44, justifyContent: "center", borderRadius: 0, borderBottomWidth: 2, paddingHorizontal: Spacing.sm },
  label: { fontWeight: "600" },
  row: { gap: Spacing.sm, paddingVertical: Spacing.sm },
  inset: { paddingHorizontal: Spacing.lg },
});
