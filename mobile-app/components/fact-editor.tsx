import React, { useState } from "react";
import { StyleSheet, TextInput, View } from "react-native";
import { AppText } from "@/components/app-text";
import { Button } from "@/components/button";
import { ChipRow } from "@/components/chip";
import { InlineError } from "@/components/state-views";
import { Radius, Spacing } from "@/constants/theme";
import { useDataSource } from "@/data/DataSourceContext";
import type { Fact, FactCategory } from "@/data/types";
import { toError } from "@/hooks/use-query";
import { useTheme } from "@/hooks/use-theme";
import { FACT_CATEGORY_LABELS } from "@/lib/format";

const categories: { value: FactCategory | "none"; label: string }[] = [
  { value: "none", label: "Uncategorized" },
  ...(["hobby", "affiliation", "visual_descriptor"] as const).map((value) => ({ value, label: FACT_CATEGORY_LABELS[value] })),
];

export function FactEditor({ fact, personId }: { fact: Fact; personId: string }) {
  const colors = useTheme();
  const { source, invalidate } = useDataSource();
  const [editing, setEditing] = useState(false);
  const [text, setText] = useState(fact.text);
  const [category, setCategory] = useState<FactCategory | "none">(fact.category ?? "none");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string>();
  const selectedCategory = category === "none" ? null : category;
  const unchanged = text.trim() === fact.text && selectedCategory === fact.category;

  async function save() {
    if (saving || !text.trim() || unchanged) return;
    setSaving(true);
    setError(undefined);
    try {
      await source.updateFact(personId, fact.id, { text: text.trim(), category: selectedCategory });
      setEditing(false);
      invalidate();
    } catch (e) {
      setError(toError(e).message);
    } finally {
      setSaving(false);
    }
  }

  if (!editing) return (
    <View style={styles.body}>
      <AppText>{fact.text}</AppText>
      <Button title="Edit fact" variant="ghost" onPress={() => {
        setText(fact.text); setCategory(fact.category ?? "none"); setError(undefined); setEditing(true);
      }} />
    </View>
  );

  return (
    <View style={styles.form}>
      <TextInput
        accessibilityLabel="Fact text"
        value={text}
        onChangeText={setText}
        multiline
        autoFocus
        maxLength={5000}
        editable={!saving}
        style={[styles.input, { color: colors.text, borderColor: colors.border, backgroundColor: colors.surface }]}
      />
      {!text.trim() ? <AppText variant="caption" tone="danger">Fact text is required.</AppText> : null}
      {!saving ? <ChipRow options={categories} value={category} onChange={setCategory} inset={false} /> : null}
      {error ? <InlineError message={error} /> : null}
      <View style={styles.actions}>
        <Button title="Cancel" variant="secondary" disabled={saving} onPress={() => setEditing(false)} />
        <Button title="Save fact" loading={saving} disabled={!text.trim() || unchanged} onPress={save} />
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  body: { gap: Spacing.xs, alignItems: "flex-start" },
  form: { gap: Spacing.sm },
  input: { borderWidth: 1, borderRadius: Radius.md, padding: Spacing.sm, fontSize: 17, minHeight: 80, textAlignVertical: "top" },
  actions: { flexDirection: "row", gap: Spacing.sm },
});
