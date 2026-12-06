//! End-to-end test of the autonomous-covenant keeper (draft KIP "Autonomous Covenants") on simnet.
//!
//! A wallet creates a `Renew` coin with a registration record in the creating transaction's payload, and from then on nobody
//! sends anything: the node's keeper notices each due execution, submits it to its own mempool, and the blocks the test mines
//! from ordinary block templates carry them, until the coin runs out and pays its end address.

use crate::common::{daemon::Daemon, fee, utils::fetch_spendable_utxos};
use kaspa_addresses::{Address, Prefix, Version};
use kaspa_alloc::init_allocator_with_default_settings;
use kaspa_consensus::params::SIMNET_PARAMS;
use kaspa_consensus_core::{
    constants::TX_VERSION_TOCCATA,
    mass::ComputeBudget,
    sign::sign_with_multiple_v2,
    subnets::SUBNETWORK_ID_NATIVE,
    tx::{MutableTransaction, Transaction, TransactionInput, TransactionOutpoint, TransactionOutput, UtxoEntry},
};
use kaspa_grpc_client::GrpcClient;
use kaspa_rpc_core::api::rpc::RpcApi;
use kaspa_txscript::{
    autonomous::{AutonomousCovenant, DUST_MIN, Template, data_hash},
    extract_script_pub_key_address, pay_to_address_script,
};
use kaspad_lib::args::Args;
use rand::thread_rng;
use std::time::Duration;

const KAS: u64 = 100_000_000;

async fn virtual_daa(client: &GrpcClient) -> u64 {
    client.get_server_info().await.unwrap().virtual_daa_score
}

/// Mines one block from the node's own template and waits until the node has processed it.
async fn mine(client: &GrpcClient, pay: &Address) {
    let before = virtual_daa(client).await;
    let template = client.get_block_template(pay.clone(), vec![]).await.unwrap();
    client.submit_block(template.block, false).await.unwrap();
    for _ in 0..200 {
        if virtual_daa(client).await > before {
            // give the mempool (and the keeper) a moment to process the block
            tokio::time::sleep(Duration::from_millis(30)).await;
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("block was not processed");
}

async fn balance(client: &GrpcClient, address: &Address) -> u64 {
    client.get_utxos_by_addresses(vec![address.clone()]).await.unwrap().iter().map(|u| u.utxo_entry.amount).sum()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn daemon_autonomous_renew_test() {
    init_allocator_with_default_settings();
    kaspa_core::log::try_init_logger("INFO,kaspa_mining=debug");

    let args = Args {
        simnet: true,
        unsafe_rpc: true,
        enable_unsynced_mining: true,
        disable_upnp: true,
        utxoindex: true,
        autonomous: true,
        ..Default::default()
    };
    let mut kaspad = Daemon::new_random_with_args(args, 10);
    let client = kaspad.start().await;

    let (miner_sk, miner_pk) = secp256k1::generate_keypair(&mut thread_rng());
    let miner = Address::new(kaspad.network.into(), Version::PubKey, &miner_pk.x_only_public_key().0.serialize());
    let (_end_sk, end_pk) = secp256k1::generate_keypair(&mut thread_rng());
    let end = Address::new(kaspad.network.into(), Version::PubKey, &end_pk.x_only_public_key().0.serialize());
    let blank = Address::new(kaspad.network.into(), Version::PubKey, &[0; 32]);

    // Mature some coinbase outputs
    let maturity = SIMNET_PARAMS.coinbase_maturity();
    for _ in 0..maturity + 3 {
        mine(&client, &miner).await;
    }
    let utxos = fetch_spendable_utxos(&client, miner.clone(), maturity).await;
    let (funding_outpoint, funding_entry) = utxos[0].clone();

    // The coin: re-post `data` every 10 DAA score, tip 0.05 KAS, then pay what is left to `end`.
    const PERIOD: u64 = 10;
    const TIP: u64 = KAS / 20;
    let data = b"autonomous covenant keeper: world snapshot #1".to_vec();
    let covenant = AutonomousCovenant::new(Template::Renew {
        period: PERIOD,
        tip: TIP,
        data_hash: data_hash(&data),
        end_spk: pay_to_address_script(&end),
    });
    let coin_spk = covenant.script_public_key().unwrap();
    let coin_address = extract_script_pub_key_address(&coin_spk, Prefix::Simnet).unwrap();

    // 0.3 KAS: continues at 0.30, 0.25 and 0.20 KAS, then ends at 0.15 paying 0.10 KAS to `end` (four executions).
    const COIN: u64 = 2 * TIP + DUST_MIN + 2 * TIP;
    assert_eq!(COIN, 30_000_000);
    let build_creating = |fee: u64| {
        Transaction::new(
            TX_VERSION_TOCCATA,
            vec![TransactionInput::new_with_compute_budget(funding_outpoint, vec![], 0, 0)],
            vec![
                TransactionOutput::new(COIN, coin_spk.clone()),
                TransactionOutput::new(funding_entry.amount - COIN - fee, pay_to_address_script(&miner)),
            ],
            0,
            SUBNETWORK_ID_NATIVE,
            0,
            covenant.registration_payload(0, &data).unwrap(),
        )
    };
    let creating_fee = fee::calc_from_probe(|| {
        let mut t = build_creating(0);
        t.inputs[0].signature_script = vec![0; 66];
        t.inputs[0].compute_commit = ComputeBudget(10).into();
        t
    }) * 2;
    let signed = sign_with_multiple_v2(
        MutableTransaction::with_entries(build_creating(creating_fee), vec![funding_entry.clone()]),
        &[miner_sk.secret_bytes()],
    )
    .unwrap();
    let mut creating = signed.tx;
    creating.inputs[0].compute_commit = ComputeBudget(10).into();
    creating.finalize();
    client.submit_transaction((&creating).into(), false).await.unwrap();

    // The tip must pay the execution's minimum relay fee
    let probe_entry = UtxoEntry::new(COIN, coin_spk.clone(), 0, false, None);
    let probe = covenant.build_execution(TransactionOutpoint::new(creating.id(), 0), &probe_entry, &data).unwrap();
    let needed = fee::calc_for_transaction(&probe);
    println!(
        "execution: {} payload bytes, compute budget {:?}, needs fee {needed}, tip {TIP}",
        probe.payload.len(),
        probe.inputs[0].compute_commit
    );
    assert!(TIP >= needed);

    // From here on the test only mines blocks. Watch the coin move along by itself, and check that each step is exactly the
    // execution we build ourselves from the same coin (the keeper's transaction is the canonical one).
    let mut seen_coin_values = vec![];
    let mut expected_next: Option<kaspa_consensus_core::tx::TransactionId> = None;
    for _ in 0..150 {
        mine(&client, &blank).await;
        let coins = client.get_utxos_by_addresses(vec![coin_address.clone()]).await.unwrap();
        if let Some(c) = coins.first()
            && seen_coin_values.last() != Some(&c.utxo_entry.amount)
        {
            println!("DAA {}: coin {} worth {}", virtual_daa(&client).await, c.outpoint.transaction_id, c.utxo_entry.amount);
            if let Some(id) = expected_next {
                assert_eq!(c.outpoint.transaction_id, id, "the coin was moved by a transaction other than the canonical execution");
            }
            seen_coin_values.push(c.utxo_entry.amount);
            let outpoint = TransactionOutpoint::from(c.outpoint);
            let entry = UtxoEntry::from(c.utxo_entry.clone());
            expected_next = Some(covenant.build_execution(outpoint, &entry, &data).unwrap().id());
        }
        let paid = client.get_utxos_by_addresses(vec![end.clone()]).await.unwrap();
        if let Some(p) = paid.first() {
            assert_eq!(Some(p.outpoint.transaction_id), expected_next, "the end payment should be the canonical last execution");
            break;
        }
    }

    assert_eq!(
        seen_coin_values,
        vec![COIN, COIN - TIP, COIN - 2 * TIP, COIN - 3 * TIP],
        "the coin should renew itself three times before ending"
    );
    assert_eq!(balance(&client, &end).await, COIN - 4 * TIP, "the last execution pays what is left to the end address");
    assert!(client.get_utxos_by_addresses(vec![coin_address.clone()]).await.unwrap().is_empty());

    client.disconnect().await.unwrap();
    drop(client);
    kaspad.shutdown();
}
