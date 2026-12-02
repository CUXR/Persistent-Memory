import React, { useState } from "react";
import { Modal, Pressable, ScrollView, StyleSheet, View } from "react-native";

import { AppText } from "@/components/app-text";
import { Button } from "@/components/button";
import { Radius, Spacing } from "@/constants/theme";
import { useDataSource } from "@/data/DataSourceContext";
import { FIXTURE_SCENARIOS } from "@/data/fixtures";
import { useTheme } from "@/hooks/use-theme";

export function FixtureControls() {
  const colors = useTheme();
  const { fixtures } = useDataSource();
  const [visible, setVisible] = useState(false);

  if (!__DEV__ || !fixtures) return null;

  return (
    <>
      <Pressable
        accessibilityRole="button"
        accessibilityLabel="Open fixture scenarios"
        onPress={() => setVisible(true)}
        style={styles.trigger}
      >
        <AppText variant="caption" tone="tint">Dev</AppText>
      </Pressable>
      <Modal visible={visible} transparent animationType="fade" onRequestClose={() => setVisible(false)}>
        <View style={styles.overlay}>
          <Pressable style={styles.backdrop} accessibilityRole="button" accessibilityLabel="Close fixture scenarios" onPress={() => setVisible(false)} />
          <View accessibilityViewIsModal style={[styles.panel, { backgroundColor: colors.background }]}>
            <AppText variant="heading" accessibilityRole="header">Preview states</AppText>
            <AppText variant="caption" tone="muted">Choose a demo-data scenario to review the screens.</AppText>
            <ScrollView>
              <View accessibilityRole="radiogroup">
                {FIXTURE_SCENARIOS.map((scenario) => {
                  const selected = fixtures.scenario === scenario.value;
                  return (
                    <Pressable
                      key={scenario.value}
                      accessibilityRole="radio"
                      accessibilityState={{ checked: selected }}
                      onPress={() => {
                        setVisible(false);
                        fixtures.setScenario(scenario.value);
                      }}
                      style={[styles.option, { backgroundColor: selected ? colors.tintSoft : colors.background, borderColor: colors.border }]}
                    >
                      <AppText tone={selected ? "tint" : "default"}>{scenario.label}</AppText>
                      {selected ? <AppText variant="caption" tone="tint">Selected</AppText> : null}
                    </Pressable>
                  );
                })}
              </View>
            </ScrollView>
            <Button title="Close" variant="secondary" onPress={() => setVisible(false)} />
          </View>
        </View>
      </Modal>
    </>
  );
}

const styles = StyleSheet.create({
  trigger: { minWidth: 44, minHeight: 44, alignItems: "center", justifyContent: "center", marginRight: Spacing.sm },
  overlay: { flex: 1, justifyContent: "center", alignItems: "center", padding: Spacing.lg },
  backdrop: { ...StyleSheet.absoluteFillObject, backgroundColor: "#00000066" },
  panel: { width: "100%", maxWidth: 420, maxHeight: "90%", padding: Spacing.lg, borderRadius: Radius.lg, gap: Spacing.md },
  option: { flexDirection: "row", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: Spacing.sm, minHeight: 48, padding: Spacing.md, borderBottomWidth: StyleSheet.hairlineWidth },
});
