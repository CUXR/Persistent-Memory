# Persistent Memory mobile app

Companion app for the glasses. It lets the wearer browse saved conversations
(episodes) and recordings the server is still processing, review and name the
people the glasses have recognized, and correct remembered facts. Saved
conversations can be deleted with confirmation; their learned facts remain saved.
The app talks only to the backend and never to the glasses directly. Display
modes are selected and applied on the glasses by the separate Kotlin app (#39).
The mobile app has no display selector or display-setting API calls.

Built with Expo (SDK 54) and expo-router. One codebase runs on Android and iOS.

## Run it

Requires Node 20+.

```sh
cd mobile-app
npm install
npx expo start
```

**On a phone (Android or iOS):** install **Expo Go** from the Play Store or App
Store, connect the phone to the same Wi-Fi as your computer, then scan the QR
code shown by `expo start` (Android: from Expo Go; iOS: with the Camera app). If
your network blocks device-to-computer traffic, run `npx expo start --tunnel`.

**Android emulator:** install Android Studio, create a device in Device Manager,
start it, then press `a` in the `expo start` terminal.

**iOS simulator (macOS only):** install Xcode, then press `i` in the
`expo start` terminal.

Checks:

```sh
npx tsc --noEmit
npm run lint
npm run test:fixtures
```

## Structure

| Path | Contents |
| --- | --- |
| `app/(tabs)/index.tsx` | History: search, saved episodes and provisional recordings |
| `app/history/[id].tsx` | Episode or recording detail and transcript (`kind` param) |
| `app/(tabs)/people.tsx` | People list, with a "Needs a name" filter |
| `app/people/[id].tsx` | Person detail: naming/renaming, summary, connections, facts |
| `components/fixture-controls.tsx` | Development-only fixture scenario picker in screen headers |
| `components/` | Shared UI: rows, badges, chips, loading/empty/error states |
| `data/types.ts` | Data contract shared with #51 |
| `data/fixtures.ts` | Fake `DataSource` used until the live API exists |
| `data/DataSourceContext.tsx` | Provides the `DataSource` to every screen |

## Data contract (#48 ↔ #51)

Screens only call the `DataSource` interface in `data/types.ts`. Its shapes
mirror `backend/app/models` and `backend/app/schema`:

- **Saved memories** are episodes (`Episode`), with the summary, transcript and
  facts learned in that conversation.
- **Provisional transcripts** are audio jobs that have not produced an episode yet
  (`Recording`, status `pending`, `processing`, `needs_review` or `failed`).
  `complete` jobs appear as episodes; `no_speech` jobs are hidden.
- **People** have a first and last name. Faces saved automatically keep the
  `Unknown person <UUID>` placeholder (`isUnnamed`) until the wearer names them.
- **Facts** carry a `fact_category` (hobby, affiliation, visual descriptor) and
  a confidence. **Relationships** come from `person_edges`.
- **Display modes** belong to the glasses (#39), per the November 14 update to
  #48. Briefings are provided by #34; the mobile app does not control the HUD.

To connect the backend, implement `DataSource` against the API and provide it in
place of `FixtureDataSourceProvider` using
`<DataSourceProvider source={liveSource}>`; screens need no changes. HTTP integration,
fetching, pagination, and live mutations are owned by #51, using the shared
contracts. Connection status is currently simulated too. The interface is ready
for coordination with #51; agreement with its owner still needs confirmation.

## Reviewing states with fixtures

The app has two tabs: **History** and **People**. The header's connection indicator
is currently simulated; there is no Glasses tab or mobile display selector.

In development builds, tap **Dev** in a screen header to choose a fixture scenario:
Normal, Empty, Server error, Slow network, Saves fail, Unidentified partner, or
Glasses offline. Unidentified partner previews #49/#54's provisional recordings
before a new person is persisted, without offering a link to a nonexistent
profile. The
picker remains accessible when a screen is empty or shows an error, so you can
return to Normal. It is hidden in production builds. Every screen's loading,
empty and error states can be reviewed with it.
Renames, fact edits, and conversation deletions persist until the app restarts.

## Acceptance checks still needed

TypeScript and lint checks can run locally using the commands above. Before
marking #48 complete, verify the fixture UI on both iOS and Android: rename a
person, load additional history/people/fact pages, and review loading, empty,
error, provisional-transcript, and save-failure states. Browser checks do not
replace running on both mobile platforms. Coordinate the shared data, states,
and actions with the owner of #51 before live integration.
