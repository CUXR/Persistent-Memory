import React, { createContext, ReactNode, useContext, useMemo, useRef, useState } from "react";

import { createFixtureDataSource, FixtureScenario } from "./fixtures";
import type { DataSource } from "./types";

type DataSourceContextValue = {
  source: DataSource;
  // Bumped after mutations so list screens refetch.
  revision: number;
  invalidate: () => void;
  // Only present while running on fixtures.
  fixtures?: {
    scenario: FixtureScenario;
    setScenario: (scenario: FixtureScenario) => void;
  };
};

const DataSourceContext = createContext<DataSourceContextValue | undefined>(undefined);

// #51 can supply its live DataSource here without changing screen components.
export function DataSourceProvider({ children, source, fixtures }: {
  children: ReactNode;
  source: DataSource;
  fixtures?: DataSourceContextValue["fixtures"];
}) {
  const [revision, setRevision] = useState(0);

  const value = useMemo<DataSourceContextValue>(
    () => ({
      source,
      revision,
      invalidate: () => setRevision((r) => r + 1),
      fixtures: fixtures ? {
        scenario: fixtures.scenario,
        setScenario: (next) => {
          fixtures.setScenario(next);
          setRevision((r) => r + 1);
        },
      } : undefined,
    }),
    [source, revision, fixtures],
  );

  return <DataSourceContext.Provider value={value}>{children}</DataSourceContext.Provider>;
}

export function FixtureDataSourceProvider({ children }: { children: ReactNode }) {
  const [scenario, setScenarioState] = useState<FixtureScenario>("normal");
  const scenarioRef = useRef(scenario);
  const [source] = useState(() => createFixtureDataSource(() => scenarioRef.current));
  const fixtures = useMemo(() => ({
    scenario,
    setScenario: (next: FixtureScenario) => {
      scenarioRef.current = next;
      setScenarioState(next);
    },
  }), [scenario]);

  return <DataSourceProvider source={source} fixtures={fixtures}>{children}</DataSourceProvider>;
}

export function useDataSource() {
  const ctx = useContext(DataSourceContext);
  if (!ctx) throw new Error("useDataSource must be used within a DataSource provider");
  return ctx;
}
