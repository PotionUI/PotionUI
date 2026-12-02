export function formatMoney(value) {
	return `$${Number(value || 0).toFixed(2)}`;
}

export function plural(count, one, many) {
	return `${count} ${count === 1 ? one : many}`;
}

export function billingNotice(totalMonthlyCost, volumeCount, unusedCount) {
	const base = `Volumes bill every hour, even with no GPU running. About ${formatMoney(totalMonthlyCost)}/mo across ${plural(volumeCount, 'volume', 'volumes')}.`;
	if (unusedCount === 0) return base;
	return `${base} ${unusedCount} ${unusedCount === 1 ? 'is' : 'are'} unused.`;
}

export function backendIdsByName(rows) {
	const ids = {};
	for (const row of rows || []) {
		if (row?.profile_name && row?.backend_id) ids[row.profile_name] = row.backend_id;
	}
	return ids;
}

export function backendHref(backendId) {
	return `/admin?tab=backends&backend=${encodeURIComponent(backendId)}`;
}

export function deleteWarning(volume) {
	return `Delete "${volume.name}" (${volume.size_gb} GB in ${volume.data_center_id})? Every model stored on it is lost and cannot be recovered. Billing for it stops.`;
}
