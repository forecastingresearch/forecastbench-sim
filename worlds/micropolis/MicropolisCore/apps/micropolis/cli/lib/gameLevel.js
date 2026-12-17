// --game-level: override the difficulty level a loaded city file sets.
//
// loadCity() restores the level saved in the .cty file (simulate.cpp, miscHist[15]);
// calling setGameLevel() right after it overrides that before the first tick. The
// level sets the chance of random disasters per turn (disasters.cpp, DisChance).

export const GAME_LEVELS = [0, 1, 2]; // easy, medium, hard
const NAMES = ['LEVEL_EASY', 'LEVEL_MEDIUM', 'LEVEL_HARD'];

function unwrap(value) {
	if (value && typeof value === 'object' && 'value' in value) return value.value;
	return value;
}

export function applyGameLevel(engine, micropolis, level) {
	if (!GAME_LEVELS.includes(level)) throw new Error(`--game-level must be one of ${GAME_LEVELS.join(', ')}, got ${level}`);
	micropolis.setGameLevel(engine.GameLevel[NAMES[level]]);
	if (unwrap(micropolis.gameLevel) !== level) throw new Error(`setGameLevel(${level}) did not take effect`);
}

export function gameLevelOf(micropolis) {
	return unwrap(micropolis.gameLevel);
}
