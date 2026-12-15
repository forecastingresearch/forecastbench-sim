// --city: a builtin city's name, or a path to a .cty file on disk (an argument ending in .cty, any case).
import fs from 'node:fs';
import path from 'node:path';

export function isCityFile(city) {
	return city.toLowerCase().endsWith('.cty');
}

// The city's name for output paths and headers: a file's name without .cty.
export function cityName(city) {
	return isCityFile(city) ? path.basename(city).slice(0, -'.cty'.length) : city;
}

// Throws for an unknown builtin, a missing file, or a file named like a builtin (their runs would share an output folder).
export function checkCity(city, builtins) {
	if (!isCityFile(city)) {
		if (!builtins.includes(city)) {
			throw new Error(`Unknown builtin city "${city}" (a city file must end in .cty). Builtins: ${builtins.join(', ')}`);
		}
	} else if (!fs.existsSync(city)) {
		throw new Error(`City file ${city} not found`);
	} else if (builtins.includes(cityName(city))) {
		throw new Error(`City file ${city} is named like the builtin city "${cityName(city)}"; rename it`);
	}
	return true;
}

// The path for loadCity(); a file is first copied into the engine's virtual filesystem.
export function cityLoadPath(engine, city) {
	if (!isCityFile(city)) return `/cities/${city}.cty`;
	const name = `${cityName(city)}.cty`;
	engine.FS_createDataFile('/', name, new Uint8Array(fs.readFileSync(city)), true, false, false);
	return `/${name}`;
}
